# import numpy as np
import re
from pathlib import Path

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from stelle.IO import reconstruct_traj
from stelle.IO import reconstruct_cores
from stelle.IO import get_name
from stelle.IO import get_details
from stelle.stelle_analysis import MarStatProp
from stelle.stelle_analysis import MarDynProp
from stelle.stelle_analysis import MarItrProp
from stelle.stelle_analysis import MarCapProp
from stelle.stelle_analysis import compute_arm_ete

# Version of the arm_ete column, stored in the static parquet metadata. Version 2: correct arm
# labels with the pins (arm_definer) and each star measured from its own core. Version 3: root
# mean square core-tip distance (before: square root of the mean distance).
ARM_ETE_VERSION = "3"


class AnalysisPipeline:
    """
    Performs the whole analysis of a trajectory starting from lammps data.
    The pipeline proceeds as follows
    1. Coarse-graining of the system
    2. Computing local quantities (per elementary ring, e.g. local twist)
    3. Compute global quantities (per catenane, e.g. Rg2, writhe)
    """

    def __init__(self, input_dir, cm_mod=0):
        """
        Initialize the analysis and in particular the coarse-graining procedure
        Parameters
        ----------
        input_dir: input directory storing the lammps trajectory with .lammpstrj  extension
        cm_mod: how the center of mass for the gyration radius is calculated
        cm =: 0->center of core, cm =: 1->geometric cm ,cm =: 2->weighted cm
        """
        self.simdir = Path(input_dir)
        self.details = AnalysisPipeline.get_details(input_dir)
        self.pref = "mar"
        self._traj = None
        self._msd_traj = None
        self._core_traj = None
        self._start_conf = None
        self._cat = None
        self._static = None
        self._interaction = None
        self._dynamical = None
        self._capture = None
        self.cm_mod = cm_mod

    def __str__(self):
        return get_name(details=self.details,prefix=False)

    def __repr__(self):
        return f"AnalysisPipeline({self.simdir})"

    @staticmethod
    def get_details(input_dir):
        input_dir = Path(input_dir)
        return get_details(input_dir.name)

    def __mkoutdir(self, outdir, flag=True):
        outdir = Path(outdir)
        sysname = self.__str__()
        (outdir / sysname).mkdir(parents=True, exist_ok=flag)
        return outdir / sysname

    @property
    def traj(self):
        if self._traj is None:
            self._traj = reconstruct_traj(self.simdir.glob(f'{self.pref}*.dat.lammpstrj'))
        return self._traj

    @property
    def msd_traj(self):
        if self._msd_traj is None:
            self._msd_traj = reconstruct_traj(self.simdir.glob(f'{self.pref}*_msd.lammpstrj'), cols=('at_id', 'type', 'x', 'y','theta'))
        return self._msd_traj

    @property
    def core_traj(self):
        if self._core_traj is None:
            self._core_traj = reconstruct_cores(self.simdir.glob(f'{self.pref}*_cores.dat'), cols=('mol_id', 'x', 'y', 'theta', 'fx', 'fy'))
        return self._core_traj

    @property
    def start_conf(self):
        if self._start_conf is None:
            self._start_conf = reconstruct_traj(self.simdir.glob(f'{self.pref}*dump'))
        return self._start_conf

    @property
    def cat(self):
        if self._cat is None:
            self._cat = self.cg(self.traj, m_a=self.m_a, verse=self.verse, twist_normals=self.twn)
        return self._cat

    @property
    def static_properties(self):
        if self._static is None:
            self._static = MarStatProp(self.traj, self.details, cm_mod=self.cm_mod)  #self.n_beads*(self.star+1)
            self._static = self._static.dai_data
        return self._static

    @property
    def dynamical_properties(self):
        if self._dynamical is None:
            self._dynamical = MarDynProp(self.msd_traj, self.core_traj, self.details)  #self.n_beads*(self.star+1)
            self._dynamical = self._dynamical.dyn_data
        return self._dynamical

    @property
    def interaction_properties(self):
        if self._interaction is None:
            self._interaction = MarItrProp(self.traj, self.core_traj, self.details)  # self.n_beads*(self.star+1)
            self._interaction = self._interaction.itr_data
        return self._interaction

    @property
    def capture_properties(self):
        if self._capture is None:
            self._capture = MarCapProp(self.traj, self.details)  # self.n_beads*(self.star+1)
            self._capture = self._capture.cap_data
        return self._capture

    def load_static_properties(self, input_dir):
        fname = self.__str__() + '_static_properties.pqt'
        bname = self.__str__() + '_static_properties_binning.csv'
        self._static = pd.read_parquet(input_dir / fname)
        self._static.binning = pd.read_csv(input_dir / bname)

    def save_static_properties(self, outdir):
        fname = self.__str__() + '_static_properties.pqt'
        bname = self.__str__() + '_static_properties_binning.csv'
        outdir = self.__mkoutdir(outdir)
        stat = self.static_properties
        write_static_parquet(stat, outdir / fname)
        stat.binning.to_csv(outdir / bname)

    def static_arm_ete_outdated(self, outdir):
        """True if a saved static file exists but its arm_ete is older than ARM_ETE_VERSION."""
        fname = Path(outdir) / self.__str__() / (self.__str__() + '_static_properties.pqt')
        if not fname.exists():
            return False
        meta = pq.read_schema(fname).metadata or {}
        return meta.get(b"arm_ete_version", b"").decode() != ARM_ETE_VERSION

    def update_arm_ete(self, outdir):
        """Recompute only arm_ete and replace it in the saved static file; the other columns are kept."""
        fname = Path(outdir) / self.__str__() / (self.__str__() + '_static_properties.pqt')
        stat = pd.read_parquet(fname)
        stat["arm_ete"] = compute_arm_ete(self.traj, self.details).reindex(stat.index)
        write_static_parquet(stat, fname)

    def load_dynamical_properties(self, input_dir):
        fname = self.__str__() + '_dynamical_properties.csv'
        self._dynamical = pd.read_csv(input_dir / fname)

    def save_dynamical_properties(self, outdir):
        fname = self.__str__() + '_dynamical_properties.csv'
        outdir = self.__mkoutdir(outdir)
        dyn = self.dynamical_properties
        dyn.to_csv(outdir / fname)

    def load_interaction_properties(self, input_dir):
        cname = self.__str__() + '_cdf_properties.pqt'
        fname = self.__str__() + '_interaction_properties.csv'
        self._interaction = pd.read_csv(input_dir / fname)
        self._interaction.cdf = pd.read_parquet(input_dir / cname)

    def save_interaction_properties(self, outdir):
        cname = self.__str__() + '_cdf_properties.pqt'
        fname = self.__str__() + '_interaction_properties.csv'
        outdir = self.__mkoutdir(outdir)
        itr = self.interaction_properties
        itr.to_csv(outdir / fname)
        itr.cdf.to_parquet(outdir / cname)

    def missing_interaction_properties(self, outdir):
        """Interaction quantities not yet in the saved interaction file (all of them if there is no file)."""
        fname = Path(outdir) / self.__str__() / (self.__str__() + '_interaction_properties.csv')
        if not fname.exists():
            return list(MarItrProp.QUANTITIES)
        saved = pd.read_csv(fname, nrows=0).columns
        return [q for q in MarItrProp.QUANTITIES if q not in saved]

    def update_interaction_properties(self, outdir, quantities):
        """Compute only the given interaction quantities and add (or overwrite) them in the saved
        interaction file; the other columns and the core distances are kept as they are."""
        fname = Path(outdir) / self.__str__() / (self.__str__() + '_interaction_properties.csv')
        itr = pd.read_csv(fname, index_col="timestep")
        new = MarItrProp(self.traj, None, self.details, quantities=quantities, cdf=False).itr_data
        itr = itr.drop(columns=list(quantities), errors="ignore").join(new)
        itr.to_csv(fname)

    def load_capture_properties(self, input_dir):
        fname = self.__str__() + '_capture_properties.csv'
        self._capture = pd.read_csv(input_dir / fname)

    def save_capture_properties(self, outdir):
        fname = self.__str__() + '_capture_properties.csv'
        outdir = self.__mkoutdir(outdir)
        cap = self.capture_properties
        cap.to_csv(outdir / fname)


def write_static_parquet(stat, fname):
    """Save the static properties, tagging the file with the arm_ete version."""
    table = pa.Table.from_pandas(stat)
    meta = dict(table.schema.metadata or {})
    meta[b"arm_ete_version"] = ARM_ETE_VERSION.encode()
    pq.write_table(table.replace_schema_metadata(meta), fname)
