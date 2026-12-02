#!/usr/bin/env python
import os
import sys
from pathlib import Path
import pandas as pd

proj_name = 'stelle'
home = Path(__file__).resolve().home()
root_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent  #home / (dir_prj+proj_name)
sys.path.insert(0, str(root_dir / 'src'))

cmod = 2 #use weighted center of mass

from stelle.analysis_pipeline import AnalysisPipeline
from stelle.stelle_analysis import MarItrProp

if __name__ == '__main__':
    input_dir = root_dir / 'data/01_raw/stelle'
    output_dir = root_dir / ('data/02_processed/stelle')
    output_dir.mkdir(parents=True, exist_ok=True)
    for sim in input_dir.glob('mar*'):
        if "video" in str(sim):
            continue
        outdir = output_dir / sim
        indir = input_dir / sim
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"Now analyzing {sim}")
        files = list(sim.glob('mar_*.dat.lammpstrj'))
        if len(files) > 0:
            pipeline = AnalysisPipeline(sim, cmod)
            p_details = pipeline.details
            # avoid re-running previous analyses if results present
            out = output_dir / str(pipeline)
            out_files = list(out.glob('*'))
            files_pqt = list(out.glob('*.pqt'))
            if len(out_files)>0: #1000 or (p_details["r_int"]!=0) or (p_details["en_pass"]>1) or (p_details["d_pass"]==0):# or (p_details["n_mol"]<2) or (p_details["r_int"]>0):# or (p_details["functionality"]!=15) or (p_details["n_beads"] !=3)
                # Already analysed: only redo what is outdated or missing
                updated = False
                if pipeline.static_arm_ete_outdated(output_dir):
                    print(f'---Recomputing arm_ete of {sim}.')
                    pipeline.update_arm_ete(output_dir)
                    updated = True
                # for several stars, add the interaction quantities that are missing
                missing = pipeline.missing_interaction_properties(output_dir) if p_details["n_mol"] > 1 else []
                if len(missing) == len(MarItrProp.QUANTITIES):
                    print(f'---No interaction file for {sim}, computing interaction properties.')
                    pipeline.save_interaction_properties(output_dir)
                    updated = True
                elif missing:
                    print(f'---Adding {", ".join(missing)} to {sim}.')
                    pipeline.update_interaction_properties(output_dir, missing)
                    updated = True
                if not updated:
                    print(f'---Analysis of {sim} already performed, skipping.')
            else:
                pipeline.save_interaction_properties(output_dir)
                pipeline.save_static_properties(output_dir)
                pipeline.save_dynamical_properties(output_dir)
                pipeline.save_capture_properties(output_dir)
        else:
            print(f'---Missing data in {sim}, skipping.')
