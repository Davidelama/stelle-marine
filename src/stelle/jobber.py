import builder as ds
import numpy as np
from pathlib import Path
import os
from builder import logtimer
from IO import get_name
import subprocess

SIMS_DIR = Path(__file__).resolve().parent            # AFM/src/sims
AFM_DIR = SIMS_DIR.parent.parent                      # AFM
RAW_DIR = AFM_DIR / "data" / "01_raw"

def job_maker(details,mode="prod"):

    if mode=="prod":
        runtime = 2e9#250e5#5e6# #cannot be larger than 2e9!
        dumptime = 1e6#125e2#2e4#
        dumptime_msd = 2e7#250e2#5e4#
        dumptime_angle = 1e4#1e3#2e1#
        restime = 1e8
    elif mode=="test":
        runtime = 250e5#2e9#250e5#5e6# #cannot be larger than 2e9!
        dumptime = 125e2#1e6#125e2#2e4#
        dumptime_msd = 250e2#2e7#250e2#5e4#
        dumptime_angle = 1e3#1e4#1e3#2e1#
        restime = 1e8
    else:
        print("Unknown mode")
        return

    queue="topolCPUQ"
    input_name="test_input.run"
    job_name="test_job.pbs"
    
    folder="stelle"

    dbuild=ds.DaisyBuilder(details)
    daisy=dbuild.build_system()

    #Path("../../data/00_external/cycles/"+daisy.name).mkdir(parents=True, exist_ok=True)
    Path(f"../../data/01_raw/{folder}/"+daisy.name).mkdir(parents=True, exist_ok=True)
    #Path("../../data/02_processed/cycles/"+daisy.name).mkdir(parents=True, exist_ok=True)
    #Path("../../data/03_analyzed/cycles/"+daisy.name).mkdir(parents=True, exist_ok=True)
    print("Creating: " + daisy.name)
    dir_name = f"../../data/01_raw/{folder}/" + daisy.name
    if delet:
        list_dir=os.listdir(dir_name)
        for item in list_dir:
            #if item.endswith(".lammpstrj") or item.endswith(".restart") or item.endswith("log") or item.endswith("dat")::
            os.remove(os.path.join(dir_name, item))

    logtimer(dumptime_msd, runtime, dir_name + "/" + "logtime.txt")
    
    lammps_input=ds.LammpsLangevinInput(daisy, runtime=runtime, restime=restime, dumptime=dumptime, timestep=dt, dumptime_angle=dumptime_angle, dumptime_msd=dumptime_msd)
    
    lammps_config=ds.LammpsDatafile(daisy)
    
    pbs_par=ds.PBSParams(name=job_name, fin=input_name, queue=queue)

    slurm_par = ds.SLURMParams(name=job_name, nnodes=1, ncores=4, partition=partition, project=project, qos=qos,  fin=input_name, delta=120)
    
    renderer=ds.SimulationRenderer(lammps_config, lammps_input, pbs_par, slurm_par, n_restarts=n_restarts, delta_box=10, suffix='')
    
    renderer.render_sim(Path(os.path.dirname(os.path.abspath(__file__))).parent.parent/"data"/"01_raw"/folder,exist_ok=True)

def job_submitter(details, env="SLURM", restart=0):

    if env not in["PBS", "SLURM"]:
        print("Environment not supported")
        return

    folder = "stelle"

    name = get_name(details)

    os.chdir(Path(f"../../data/01_raw/{folder}/"+name))

    shfile = "chain"

    if env=="SLURM":
        shfile = "s"+shfile

    if restart:
        shfile = shfile+"_restart"

    shfile = shfile+".sh"

    command = ['chmod', "+x", shfile]

    subprocess.run(command)

    command = ["./" + shfile]

    subprocess.run(command)

    os.chdir(Path(f"../../" ))

def job_executer(details, restart=0, ncpus=1, time="00:01:00", seed=None):

    folder = "stelle"

    name = get_name(details)

    cwd = os.getcwd()  # folder to come back to at the end
    os.chdir(RAW_DIR / folder / name)

    if seed is None:
        seed = int.from_bytes(os.urandom(3), 'little')

    if restart:
        if os.path.exists(f"thermalized.dat"):
            restart_t="0"
        else:
            restart_t="1"
        command = ['mpirun', "-np", str(ncpus), str(AFM_DIR / "bin" / "lmp_mpi_25"), "-v", "seed", str(seed), "-v", "time", time, "-v", "restart", "1", "-v", "restart_t", restart_t, "-in", name + ".lmp"]
    else:
        command = ['mpirun', "-np", str(ncpus), str(AFM_DIR / "bin" / "lmp_mpi_25"), "-v", "seed", str(seed), "-v", "minimize", "1", "-v", "time", time, "-v", "datafile", name + ".dat", "-in", name + ".lmp"]

    try:
        with open("log", "a") as logf:
            subprocess.run(command, stdout=logf, stderr=subprocess.STDOUT)
        #subprocess.run(command)
    finally:
        os.chdir(cwd)  # was "../../", which left us in data/01_raw instead of the starting folder

sigma=15                    #diameter of bead in mm. This does not enter in the simulation, as it is automatically set to 1, just makes it easier to define the other parameters
n_mol=1                     #number of molecules (not yet fully implemented)
n_beads=[11]#[5,7,9,11,13,15]    #number of beads per arm
r_core=20/(2*sigma)         #core radius (units of bead diameters)
n_restarts=0                #number of times simulation is automatically restarted on cluster
gh=0                        #molecules do not interact with each other (not yet fully implemented)
r_conf=150.0/sigma          #radius of confinement in sigma. If 0, there is no confinement
peclet=35/sigma             #peclet number (self propulsion strength) in sigma/s
Dt=0.01 #v0c**2/Drc/2                   #defines translational diffusion coefficient in sigma^2/s
Dr=0.8                      #defines the rotational diffusion coefficient Dr in rad^2/s
passive_star=False
if passive_star:
    peclet=0
    Dt = (35/sigma)**2/Dr/2
r_bond=17/sigma             #size of bead-bead bonds in sigma
r_cbond=(10-1.5)/sigma      #distance of arm grafting locations on the core with respect to the core center in sigma
brownian=0                  #0 for Langevin dynamics, 0 for Brownian dynamics
gamma=100                   #determines the friction coefficient gamma (choose big for overdamped dynamics)
dt=min(0.001,0.01/gamma)    #timestep in s
if brownian:                #Brownian dynamics requires a smaller timestep
    dt=0.0001
fs=[3]#[3,6]#[3,4,5,6]                #number of arms of the star (functionality). This is also an example of vector of parameters for multiple simulations
r_ints=[0]#[4,5,6,7,8,9,10,12,14,16,18,20]          #calculation of effective interaction between stars in sigma. If r_int>0, this automatically sets mol=2, gh=0, rconf=0, fixes the core positions and outputs their forces
contact=1                   #if 1, introduces contact friction between particles and walls
rolling=1                   #if 1, introduce rolling friction in the system
d_pass=[0.07]#[0.01, 0.03,0.05,0.07,0.1,0.15,0.2]                #if >0, introduce passive particles to be captured by the stars
r_pass=5/sigma             #radius of passive particles
Dt_pass=[0.015]               #traslational diffusion of passive particles
gam_pass=[30]                  #friction coefficient of passive particles
kn_pass=1e5
en_pass=50.0
kt_pass=1e6
et_pass=0.1             #10 maximizes
mu_pass=0.0             #10
kr_pass=1e5
er_pass=50.0
mr_pass=0.2             #1.0
mu_pass_wall=.0#1.5           #friction coefficient between passive particles and confinement wall
mr_pass_wall=.0#1.0           #rolling friction coefficient between passive particles and confinement wall
epsattr = [0]#,.02,.05,.1]
rcutattr = [1.5]#,2,3,4,5]
epsattra = [0]#[1]             #attraction between active monomers (type 3)
rcutattra = [3]
cap_pe = [47/sigma]#[35/sigma,47/sigma]
core_pe = [0]
Drotfactors = [2.0]#[1.0,2.0,1.0]         #multiplies the rotational diffusion of passive particles
exppass = [True]#[True,True,False]  #if True (and cap_pe>0), use experimental rotational parameters for passive particles; zipped with Drotfactors



delet=True              #delete old data
partition='boost_usr_prod'
qos='normal' #'boost_qos_lprod'
project='INF26_biophys'
mode="prod"#"test"#"prod"


assert len(Drotfactors) == len(exppass), "Drotfactors and exppass must have the same length"

Nsims=1
if Nsims==1:
    seeds=[None]
else:
    seeds=1+np.arange(Nsims)*1000

#al_defs=np.linspace(0,100,num=26,endpoint=True)

for seed in seeds:
    for fval in fs:
        for nval in n_beads:
            for rint in r_ints:
                for d_pas in d_pass:
                    for Dt_pas in Dt_pass:
                        for gam_pas in gam_pass:
                            for epsatt in epsattr:
                                for rcutatt in rcutattr:
                                    for epsatta in epsattra:
                                        for rcutatta in rcutattra:
                                            for cppe in cap_pe:
                                                for crpe in core_pe:
                                                  for Drotf, exppas in zip(Drotfactors, exppass):
                                                    details = {"n_beads": nval, "n_mol": n_mol,"functionality": fval,
                                                                "r_core": r_core, "peclet":peclet, "r_conf":r_conf, "r_bond":r_bond, "r_cbond":r_cbond,
                                                                "r_int":rint, "d_pass":d_pas, "r_pass":r_pass, "Dt_pass":Dt_pas, "gam_pass":gam_pas,
                                                                "kn_pass":kn_pass, "en_pass":en_pass, "kt_pass":kt_pass, "et_pass":et_pass, "mu_pass":mu_pass,
                                                                "kr_pass":kr_pass, "er_pass":er_pass, "mr_pass":mr_pass, "mu_pass_wall":mu_pass_wall, "mr_pass_wall":mr_pass_wall, "cap_pe":cppe, "core_pe":crpe,"seed_start": seed, "ghost":gh,
                                                                "brownian":brownian, "Dr":Dr, "Dt":Dt, "gamma":gamma, "contact":contact, "rolling":rolling, "epsattr":epsatt, "rcutattr":rcutatt, "epsattra":epsatta, "rcutattra":rcutatta, "Drotfactor":Drotf, "exppass":exppas, "mode":mode}

                                                    job_maker(details,mode=mode)
                                                    job_executer(details, time="01:00:00",ncpus=2)
                                                    #job_submitter(details)