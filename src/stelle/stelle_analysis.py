import numpy as np
import pandas as pd
from copy import deepcopy
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
import math
from scipy.spatial import Voronoi
from scipy.spatial.distance import cdist

class MarStatProp:
    """
    Compute and store static properties of a daisy
    cm_mod: how the center of mass for the gyration radius is calculated
    cm =: 0->center of core, cm =: 1->geometric cm ,cm =: 2->weighted cm
    """

    def __init__(self, cgtraj, details, cm_mod=0, n_bins=54, dmax=80.25/15):
        self.cgtraj = cgtraj.loc[cgtraj["type"] %2 ==1].copy()
        self.details = details
        self.dmax = dmax
        self.cm_mod = cm_mod
        self.n_bins = n_bins
        if self.cm_mod==2:
            self.cgtraj.loc[:,"weight"] = np.ones((self.cgtraj.shape[0]))
            self.cgtraj.loc[self.cgtraj['type'] == 1, 'weight'] = (self.details["r_core"] * 2) ** 2
        self.cgtraj.loc[:,"sqdist"] = self.cgtraj.groupby(["timestep", "mol_id"], group_keys=False).apply(cm_dist,center=self.cm_mod)
        self.cgtraj.loc[:,"sqrad"] = self.cgtraj.groupby(["timestep", "mol_id"], group_keys=False).apply(cm_dist, center=0)
        self.cgtraj = arm_definer(self.cgtraj, self.details).copy()
        self._gyration = None
        self._arm_ete = None
        self._asphericity = None
        self._rad_density = None
        self._form = None
        self.binning = None
        self.dai_data = pd.merge(pd.merge(pd.merge(pd.merge(self.gyration, self.asphericity,on=["timestep", "mol_id"]), self.rad_density, on=["timestep", "mol_id"]), self.arm_ete, on=["timestep", "mol_id"]), self.form, on=["timestep", "mol_id"])
        self.dai_data.binning = None
        self.dai_data.binning = self.binning

    @property
    def gyration(self):
        if self._gyration is None:
            all_mols = self.cgtraj.groupby(["timestep", "mol_id"])
            weighted=False
            if self.cm_mod>1:
                weighted=True
            self._gyration = all_mols.apply(gyr_func, weighted=weighted)
            self._gyration.rename("gyration", inplace=True)
        return self._gyration

    @property
    def arm_gyration(self):
        if self._arm_gyration is None:
            all_mols = self.cgtraj.groupby(["timestep", "mol_id"])
            self._arm_gyration = all_mols.apply(arm_gyr_func)
            self._arm_gyration.rename("arm_gyration", inplace=True)
        return self._arm_gyration

    @property
    def arm_ete(self):
        if self._arm_ete is None:
            self._arm_ete = arm_ete_from_arms(self.cgtraj)
        return self._arm_ete

    @property
    def asphericity(self):
        if self._asphericity is None:
            all_mols = self.cgtraj.groupby(["timestep", "mol_id"])
            self._asphericity = all_mols.apply(asph, center=0)
            self._asphericity.rename("asphericity", inplace=True)
        return self._asphericity

    @property
    def rad_density(self):
        if self._rad_density is None:
            self.cgtraj["dist"] = self.cgtraj.sqrad.apply(np.sqrt)
            dmin = 0#self.details["r_core"] / 2 + .5
            dmax = self.dmax#min(self.cgtraj.dist.max(), np.sqrt(self.hlim * 20) + dmin)

            all_mols = self.cgtraj.groupby(["timestep", "mol_id"])
            self._rad_density = all_mols.dist.apply(function_hist, dmin, dmax, self.n_bins)
            self._rad_density.rename("rad_density", inplace=True)
            self.binning = pd.DataFrame(
                {"rad_density": np.linspace(dmin, dmax, self.n_bins) + (dmax - dmin) / (self.n_bins * 2)})
            #plt.plot(self.binning,self._rad_density.mean())
            #plt.show()
        return self._rad_density

    @property
    def form(self):
        if self._form is None:
            all_mols = self.cgtraj.groupby(["timestep", "mol_id"])
            self._form = all_mols.apply(form_func)
            self._form.rename("form_factor", inplace=True)
        return self._form

class MarItrProp:
    """
    Compute and store interaction properties of a daisy
    cm_mod: how the center of mass for the gyration radius is calculated
    cm =: 0->center of core, cm =: 1->geometric cm ,cm =: 2->weighted cm
    """

    QUANTITIES = ("hull_intersection", "contact_ratio", "close_ratio", "wrap_angle")

    def __init__(self, cgtraj, core_traj, details, quantities=QUANTITIES, cdf=True):
        """
        quantities: per-frame quantities to compute (columns of itr_data)
        cdf: also compute the core distances and forces (itr_data.cdf), needs core_traj
        """
        self.cgtraj = cgtraj.loc[cgtraj["type"] %2 ==1].copy()
        self.core_traj = core_traj.copy() if core_traj is not None else None
        self.details = details
        self.cgtraj = arm_definer(self.cgtraj, self.details).copy()
        self._contact_ratio = None
        self._close_ratio = None
        self._hull_intersection = None
        self._wrap_angle = None
        self._core_dist_force = None
        self.itr_data = pd.concat([getattr(self, q) for q in quantities], axis=1)
        if cdf:
            self.itr_data.cdf = self.core_dist_force.copy()

    @property
    def contact_ratio(self):
        if self._contact_ratio is None:
            all_mols = self.cgtraj.groupby(["timestep"])
            self._contact_ratio = all_mols.apply(ctc_func, self.details)
            self._contact_ratio.rename("contact_ratio", inplace=True)
        return self._contact_ratio

    @property
    def close_ratio(self):
        if self._close_ratio is None:
            all_mols = self.cgtraj.groupby(["timestep"])
            self._close_ratio = all_mols.apply(clr_func, self.details)
            self._close_ratio.rename("close_ratio", inplace=True)
        return self._close_ratio

    @property
    def hull_intersection(self):
        if self._hull_intersection is None:
            all_mols = self.cgtraj.groupby(["timestep"])
            self._hull_intersection = all_mols.apply(hull_func, self.details)
            self._hull_intersection.rename("hull_intersection", inplace=True)
        return self._hull_intersection

    @property
    def wrap_angle(self):
        if self._wrap_angle is None:
            all_mols = self.cgtraj.groupby(["timestep"])
            self._wrap_angle = all_mols.apply(wrap_func, self.details)
            self._wrap_angle.rename("wrap_angle", inplace=True)
        return self._wrap_angle

    @property
    def core_dist_force(self):
        if self._core_dist_force is None:
            trj = self.core_traj.copy()
            trj.reset_index(level='timestep', inplace=True)
            time=trj["timestep"].unique()
            cdf=pd.DataFrame({})
            if self.details["n_mol"]<2:
                cdf = pd.DataFrame({"timestep": time, "dist": 0, "force": 0, "tag": 0})
                self._core_dist_force = cdf.set_index(["timestep", "tag"]).sort_index()
                return self._core_dist_force
            count=1
            for j in trj.mol_id.unique():
                r1 = trj.loc[trj["mol_id"] == j][["x", "y"]].values
                f1 = trj.loc[trj["mol_id"] == j][["fx", "fy"]].values
                for k in trj.mol_id.unique():
                    if k>=j:
                        continue

                    r2 = trj.loc[trj["mol_id"] == k][["x", "y"]].values
                    f2 = trj.loc[trj["mol_id"] == k][["fx", "fy"]].values
                    dr = r2 - r1
                    df = f2 - f1
                    dist=np.sqrt(np.einsum('ij,ij->i', dr, dr))
                    force = np.einsum('ij,ij->i', dr, df) / dist
                    df = pd.DataFrame({"timestep": time,"dist": dist,"force": force,"tag": count})
                    df["tag"]=count
                    cdf=pd.concat([cdf,df],ignore_index=True)
                    count += 1
            self._core_dist_force = cdf.set_index(["timestep", "tag"]).sort_index()
        return self._core_dist_force

class MarDynProp:
    """
    Compute and store static properties of a daisy
    cm_mod: how the center of mass for the gyration radius is calculated
    cm =: 0->center of core, cm =: 1->geometric cm ,cm =: 2->weighted cm
    """

    def __init__(self, msd_traj, core_traj, details):
        self.msd_traj = msd_traj.loc[msd_traj["type"] %2 ==1].copy()
        self.core_traj = core_traj.copy()
        self.details = details
        self.msd_data = msd_func(self.msd_traj.copy(), self.details)
        self.rmsd_data = rmsd_func(self.msd_traj, self.core_traj, self.details)
        self.dyn_data = pd.merge(self.msd_data, self.rmsd_data, on=["time"])

class MarCapProp:
    """
    Compute and store static properties of a daisy
    cm_mod: how the center of mass for the gyration radius is calculated
    cm =: 0->center of core, cm =: 1->geometric cm ,cm =: 2->weighted cm
    """

    def __init__(self, cgtraj, details):
        self.cgtraj = cgtraj.loc[cgtraj["type"]!=2].copy()
        self.details = details
        self._hull_cap_rat = None
        self.cap_data =self.hull_cap_rat.copy()

    @property
    def hull_cap_rat(self):
        if self._hull_cap_rat is None:
            all_mols = self.cgtraj.groupby(["timestep"])
            self._hull_cap_rat = all_mols.apply(hcr_func, self.details)
            self._hull_cap_rat.rename("hull_cap_rat", inplace=True)
        return self._hull_cap_rat

def gyr_func(grp, weighted=False):
    if weighted:
        avg = np.sqrt((grp.sqdist * grp.weight).sum() / grp.weight.sum())
    else:
        avg = np.sqrt(grp.sqdist.mean())
    return (avg)  #we "forget" that the core colloid has a huge mass - talk about it with Luca?

def arm_gyr_func(grp):
    arm_sqdist=grp.loc[grp["arm"]!=0].groupby(["arm"], group_keys=False).apply(cm_dist,center=1)
    return (np.sqrt(arm_sqdist.mean().mean()))

def compute_arm_ete(traj, details):
    """arm_ete per frame and star (as in MarStatProp), from a raw trajectory."""
    return arm_ete_from_arms(arm_definer(traj.loc[traj["type"] % 2 == 1].copy(), details))

def arm_ete_from_arms(cgtraj):
    """
    arm_ete per frame and star from a trajectory with arm labels (arm_definer): root mean square,
    over the arms of the star, of the distance between the core and the arm tip (highest at_id).
    Indexed by (timestep, mol_id).
    """
    cg = cgtraj.reset_index()
    cores = cg[cg.type == 1].groupby(["timestep", "mol_id"])[["x", "y"]].first()
    mono = cg[cg.arm != 0]
    tips = mono.loc[mono.groupby(["timestep", "arm"]).at_id.idxmax()]
    ctr = cores.loc[pd.MultiIndex.from_arrays([tips.timestep, tips.mol_id])].values
    d2 = (tips.x.values - ctr[:, 0])**2 + (tips.y.values - ctr[:, 1])**2
    d2 = pd.Series(d2, index=pd.MultiIndex.from_arrays([tips.timestep, tips.mol_id]))
    return np.sqrt(d2.groupby(level=["timestep", "mol_id"]).mean()).rename("arm_ete")

def form_func(grp):
    vals=50 #50 was the original value
    qrand=30
    qvals=np.logspace(-2,3,num=vals)

    qall = np.random.rand(vals,qrand,2)
    qnorm = np.linalg.norm(qall, axis=2)
    qall = qall/qnorm[:,:,None]*qvals[:,None,None]


    ctr = grp.loc[grp.type == 1, ["x", "y"]].values[0]
    sub = grp[["x", "y"]].values - ctr


    form=np.zeros((vals,qrand))
    for i in np.arange(vals):
        for j in np.arange(qrand):
            form[i, j] = np.abs(np.mean(np.exp(1j * np.dot(sub,qall[i,j])))) ** 2
    return np.mean(form,axis=1)

def ctc_func(grp,details):
    if details["n_mol"]<2:
        return 0
    n_tot = grp.at_id.nunique()
    points = np.array([grp.x.values, grp.y.values]).transpose()
    vor = Voronoi(points)
    r_p = vor.ridge_points
    neighbors = np.zeros((n_tot, 20), dtype=int) - 1  # [[] for particle in range(n_tot)]
    n_counter = np.zeros(n_tot, dtype=int)
    for ridge in r_p:
        neighbors[ridge[0], n_counter[ridge[0]]] = ridge[1]
        neighbors[ridge[1], n_counter[ridge[1]]] = ridge[0]
        n_counter[ridge] += 1

    contact_rate = 0
    count = 0
    mids = grp.mol_id.values
    for part in range(n_tot):
        for m, part2 in enumerate(neighbors[part][neighbors[part] >= 0]):
            count += 1
            if mids[part] != mids[part2]:
                contact_rate += 1
    contact_rate = contact_rate / count
    return contact_rate

def clr_func(grp,details):
    dist_close = 1.5
    if details["n_mol"]<2:
        return 0
    points = np.array([grp.x.values,grp.y.values]).transpose()
    rclose=0
    count=0
    for j in grp.mol_id.unique():
        for k in grp.mol_id.unique():
            if k>=j:
                continue
            pointj=points[grp.mol_id==j,:]
            pointk=points[grp.mol_id==k,:]
            dist_jk = cdist(pointj, pointk)
            count+=1
            rclose+=(np.sum(dist_jk<dist_close)/dist_jk.size-rclose)/count
    return rclose

def wrap_geometry(grp, dist_contact=1.5):
    """
    Wrapping of one frame. For an ordered pair of stars (A, B): the beads of A closer than
    dist_contact to any bead of B, and the angle around the core of B that they cover, i.e.
    2*pi minus the largest angular gap between them (~0 when the stars touch on one side, up to
    2*pi when A surrounds B). Returns the pair with the largest angle as a dict with keys
    wrapper, wrapped (mol ids), points (touching beads of the wrapper), core (core of the wrapped
    star), start (angle where the covered arc starts, counterclockwise) and angle; None if no
    star touches another with at least two beads.
    """
    points = grp[["x", "y"]].values
    mids = grp.mol_id.values
    is_core = grp.type.values == 1
    mol_ids = np.unique(mids)
    best = None
    for a in mol_ids:
        for b in mol_ids:
            if b <= a:
                continue
            close = cdist(points[mids == a], points[mids == b]) < dist_contact
            # A around B (A's beads touching B), then B around A
            for wrapper, wrapped, touching in ((a, b, close.any(axis=1)), (b, a, close.any(axis=0))):
                if touching.sum() < 2:
                    continue
                pts = points[mids == wrapper][touching]
                core = points[(mids == wrapped) & is_core][0]
                theta = np.sort(np.arctan2(pts[:, 1] - core[1], pts[:, 0] - core[0]))
                gaps = np.diff(np.append(theta, theta[0] + 2*np.pi))
                k = gaps.argmax()
                angle = 2*np.pi - gaps[k]
                if best is None or angle > best["angle"]:
                    best = dict(wrapper=wrapper, wrapped=wrapped, points=pts, core=core,
                                start=theta[(k + 1) % len(theta)], angle=angle)
    return best

def wrap_func(grp, details, dist_contact=1.5):
    """Wrapping angle (radians) of one frame, maximum over ordered pairs of stars (see wrap_geometry)."""
    if details["n_mol"] < 2:
        return 0
    geo = wrap_geometry(grp, dist_contact)
    return 0. if geo is None else geo["angle"]

def hull_func(grp,details):
    if details["n_mol"]<2:
        return 0
    points = np.array([grp.x.values,grp.y.values]).transpose()
    hulls=[]
    polys=[]
    intersections=[]
    for j in grp.mol_id.unique():
        hval=ConvexHull(points[grp.mol_id==j,:])
        hull_pts=points[grp.mol_id==j,:][hval.vertices]
        hull_pts=np.vstack([hull_pts, hull_pts[0]])
        poly = Polygon(hull_pts)
        hulls+= [hull_pts]
        polys += [poly]
        for k in range(j-1):
            intersections += [polys[k].intersection(polys[j-1])]

    big_poly=deepcopy(polys[0])
    for h in polys[1:]:
        big_poly=big_poly.union(h)

    big_its=deepcopy(intersections[0])
    for h in intersections[1:]:
        big_its=big_its.union(h)

    return big_its.area/big_poly.area

def hcr_func(grp,details):
    if details["d_pass"]==0:
        return 0
    stars = grp.loc[grp.type != 4]
    passives = grp.loc[grp.type == 4]
    points = np.array([stars.x.values,stars.y.values]).transpose()
    pass_points = np.array([passives.x.values,passives.y.values]).transpose()
    cap_set=set()
    for j in stars.mol_id.unique():
        tri = Delaunay(points[stars.mol_id==j,:])
        inside = tri.find_simplex(pass_points) >= 0
        cap_set=set(np.where(inside)[0]) | cap_set

    return len(cap_set)/len(passives)



def cm_dist(grp, center=0):
    if center == 0:
        ctr = grp.loc[grp['at_id'] == 1].head(1)[["x", "y"]]
    elif center == 1:
        ctr = grp.mean()[["x", "y"]]
    else:
        ctr = np.average(grp[["x", "y"]], weights=grp["weight"], axis=0)

    sub = grp[["x", "y"]] - ctr
    grp["sqdist"] = sub.x ** 2 + sub.y ** 2
    return (grp["sqdist"])

def asph(grp,center=0, pbc_L=0):
    if center == 0:
        ctr = grp.loc[grp.type == 1].head(1)[["x", "y"]]
    elif center == 1:
        ctr = grp.mean()[["x", "y"]]
    else:
        ctr = np.average(grp[["x", "y"]], weights=grp["weight"], axis=0)
    sub = grp[["x", "y"]] - ctr
    if pbc_L>0:
        sub -= np.rint(sub / pbc_L) * pbc_L

    pos = np.array([sub.x.values,sub.y.values])

    gyr_tens = np.array([[np.mean(pos[i]*pos[j]) for i in range(2)] for j in range(2)])
    EV , evec = np.linalg.eig(gyr_tens)
    axis=np.sqrt(EV)
    A=((axis[0]-axis[1])**2)/(np.sum(axis)**2)
    return A

def function_hist(seq, ini, final, nbins):
    vector = seq.values
    bins = np.linspace(ini, final, nbins + 1)
    hist = np.histogram(np.array(vector), bins, range=(ini, final))
    return hist[0]

def arm_definer(cgtraj, details):
    """
    Label each particle with its arm (0 for the cores, 1..f for the first star, f+1..2f for the
    second, ...). Within a star the at_id run from the core (lowest) to the tip of the last arm
    (highest) and each arm occupies the same number of consecutive at_id, with or without a pin
    at its start, so the arm length is taken from the at_id range of each star. Works also when
    the pins (type 2) have been filtered out.
    """
    f = details["functionality"]
    first = cgtraj.groupby("mol_id").at_id.transform("min")
    last = cgtraj.groupby("mol_id").at_id.transform("max")
    n_star = last - first + 1
    if ((n_star - 1) % f != 0).any():
        raise ValueError("arm_definer: the number of particles per star is not 1 + f * (arm length)")
    arm_len = (n_star - 1) // f
    cgtraj.loc[:, "arm"] = (cgtraj.at_id - first - 1) // arm_len + 1 + f*(cgtraj.mol_id - 1)
    cgtraj.loc[cgtraj.type == 1, "arm"] = 0
    return cgtraj

def rmsd_func(traj, traj_unwrap, details):
    if details['brownian'] == 0:
        dt = min(0.001, 0.01 / details["gamma"])
    else:
        dt = 0.0001

    traj_unwrap.reset_index(level='timestep', inplace=True)
    times_unwrap = pd.unique(traj_unwrap['timestep'])
    trajlistunwrap = np.array([data["theta"] for _, data in traj_unwrap.groupby(["timestep"])])
    #plt.plot(times_unwrap,trajlistunwrap[:,0]/np.pi,'b',ls="--")
    trajlistunwrap = np.unwrap(trajlistunwrap, axis=0)
    #plt.plot(times_unwrap,trajlistunwrap[:,0]/np.pi,'r',ls="--")


    tmax = traj.index.max()[1]
    nmax = int(np.log2(tmax)) + 1

    frames = 2 ** np.arange(nmax)

    msd_c = np.zeros(nmax)
    msd_c_std = np.zeros(nmax)

    traj.reset_index(level='timestep', inplace=True)
    times = pd.unique(traj['timestep'])
    unwrap_idx = np.zeros(len(times))
    trajlistc = np.array([data[data.type == 1]["theta"] for _, data in traj.groupby(["timestep"])])
    #plt.plot(times,np.unwrap(trajlistc[:,0])/np.pi,'b',lw=2)
    for i, time in enumerate(times):
        idx = find_nearest(times_unwrap, time)
        trajlistc[i] += np.rint((trajlistunwrap[idx] - trajlistc[i]) / (2 * np.pi)) * np.pi * 2

    maxrot=np.max(np.abs(trajlistunwrap[1:,0]-trajlistunwrap[:-1,0])/np.pi)
    if maxrot > 0.5:
        print(f"Dangerously large core rotations: {maxrot}")
    #plt.plot(times,trajlistc[:,0]/np.pi,'r',lw=2)
    # plt.show()
    #plt.plot(times_unwrap[1:],np.abs(trajlistunwrap[1:,0]-trajlistunwrap[:-1,0])/np.pi,'g')
    #plt.show()

    utr, utc = np.triu_indices(len(times), 1)
    diffs = np.abs(times[utr] - times[utc])

    for i, tval in enumerate(frames):
        cond = diffs == tval
        nvals = min(np.sum(cond), tmax // tval)

        msdvalc = (trajlistc[utr[cond], :] - trajlistc[utc[cond], :]) ** 2
        msd_c[i] = np.mean(msdvalc)
        msd_c_std[i] = np.std(msdvalc) / np.sqrt(nvals)
        # msd[i]=np.mean((trajlist[utr[cond],1]-trajlist[utc[cond],1])**2+(trajlist[utr[cond],2]-trajlist[utc[cond],2])**2)

    t = frames * dt
    results = pd.DataFrame(columns=["time", "angle_msd_core", "angle_msd_core_std"], data=np.c_[t, msd_c, msd_c_std])
    return results


def find_nearest(array,value):
    idx = np.searchsorted(array, value, side="left")
    if idx > 0 and (idx == len(array) or math.fabs(value - array[idx-1]) < math.fabs(value - array[idx])):
        return idx-1
    else:
        return idx

def msd_func(traj, details):
    if details['brownian'] == 0:
        dt = min(0.001, 0.01 / details["gamma"])
    else:
        dt = 0.0001

    # plt.hist(traj.theta, range=(-np.pi, np.pi), bins=np.linspace(-np.pi, np.pi, 20))
    # plt.show()

    tmax = traj.index.max()[1]
    nmax = int(np.log2(tmax)) + 1

    frames = 2 ** np.arange(nmax)
    msd = np.zeros(nmax)
    msd_std = np.zeros(nmax)

    msd_c = np.zeros(nmax)
    msd_c_std = np.zeros(nmax)

    traj.reset_index(level='timestep', inplace=True)
    times = pd.unique(traj['timestep'])
    trajlist = np.array([data[data.type %2 ==1][["x", "y"]] for _, data in traj.groupby(["timestep"])])
    trajlistc = np.array([data[data.type == 1][["x", "y"]] for _, data in traj.groupby(["timestep"])])
    utr, utc = np.triu_indices(len(times), 1)
    diffs = np.abs(times[utr] - times[utc])

    for i, tval in enumerate(frames):
        cond = diffs == tval
        nvals = min(np.sum(cond), tmax // tval)
        msdval = np.sum((trajlist[utr[cond], :, :] - trajlist[utc[cond], :, :]) ** 2, axis=2)
        msd[i] = np.mean(msdval)
        msd_std[i] = np.std(msdval) / np.sqrt(nvals)

        msdvalc = np.sum((trajlistc[utr[cond], :, :] - trajlistc[utc[cond], :, :]) ** 2, axis=2)
        msd_c[i] = np.mean(msdvalc)
        msd_c_std[i] = np.std(msdvalc) / np.sqrt(nvals)
        # msd[i]=np.mean((trajlist[utr[cond],1]-trajlist[utc[cond],1])**2+(trajlist[utr[cond],2]-trajlist[utc[cond],2])**2)

    t = frames * dt
    results = pd.DataFrame(columns=["time", "msd_tot", "msd_tot_std", "msd_core", "msd_core_std"],
                               data=np.c_[t, msd, msd_std, msd_c, msd_c_std])

    return results

def msd_pass_func(traj, details):
    if details['brownian'] == 0:
        dt = min(0.001, 0.01 / details["gamma"])
    else:
        dt = 0.0001

    # plt.hist(traj.theta, range=(-np.pi, np.pi), bins=np.linspace(-np.pi, np.pi, 20))
    # plt.show()

    tmax = traj.index.max()[1]
    nmax = int(np.log2(tmax)) + 1

    frames = 2 ** np.arange(nmax)
    msd = np.zeros(nmax)
    msd_std = np.zeros(nmax)

    msd_c = np.zeros(nmax)
    msd_c_std = np.zeros(nmax)

    traj.reset_index(level='timestep', inplace=True)
    times = pd.unique(traj['timestep'])
    trajlist = np.array([data[data.type==4][["x", "y"]] for _, data in traj.groupby(["timestep"])])
    utr, utc = np.triu_indices(len(times), 1)
    diffs = np.abs(times[utr] - times[utc])

    for i, tval in enumerate(frames):
        cond = diffs == tval
        nvals = min(np.sum(cond), tmax // tval)
        msdval = np.sum((trajlist[utr[cond], :, :] - trajlist[utc[cond], :, :]) ** 2, axis=2)
        msd[i] = np.mean(msdval)
        msd_std[i] = np.std(msdval) / np.sqrt(nvals)

    t = frames * dt
    results = pd.DataFrame(columns=["time", "msd_tot", "msd_tot_std"],
                               data=np.c_[t, msd, msd_std])

    return results