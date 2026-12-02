import numpy as np
from lal import gpstime
from datetime import timedelta
#could leave container info

class merger_universe():
    def __init__(self):
        self.redshift = np.float64()
        self.contain_BBH = np.bool(False)
        self.contain_BNS = np.bool(False)
        self.contain_NSBH = np.bool(False)
        self.used_detectors = []
        self.detection_SNR = np.float64(8)
        self.sim_years = np.float64(1)
        self.start_gpstime = gpstime.gps_time_now()
        self.start_utctime = gpstime.gps_to_utc(self.start_gpstime)
        self.end_utctime = self.start_utctime + timedelta(days = 365)   #changed further on
        self.end_gpstime = gpstime.utc_to_gps(self.end_utctime)
        self.simnumber = np.int32()
        self.merger_total_number = np.int32()   #all mergers to that z in one year
        #self.all_SNR = np.array([],dtype=np.float64)
        self.max_freq_det = np.float64()
        self.used_detectors = []
        self.PSD_names = [] #PSD names in same order as detectors
        self.detector_attr = {}
        self.used_species = []
        self.merger_species = {}

    def init_detector_attr(self, name):#detector information thats not already implemented, can be saved here
        class Base_Carrier2:
            def __init__(self):
                self.name = name
                self.used_PSD_freq = np.array([],dtype=np.float64)
                self.used_PSD_val = np.array([],dtype=np.float64)
                self.SNR_intf = np.array([],dtype=np.float64)
        setattr(self, name, Base_Carrier2())
        self.detector_attr[name] = getattr(self, name) 

    def init_merger_species(self, name):
        class Base_Carrier:
            def __init__(self):
                self.name = name
                self.merger_starttime = np.array([],dtype=np.float64)#marks starttime of the signal
                self.merger_coatime = []
                self.merger_endtime = []
                self.merger_simnumber = np.int32(0)
                self.merger_total_number = np.int32()   #only total number to that z
                self.dist_in_z = np.array([],dtype=np.float64)
                self.masses = []
                self.m1 = np.array([],dtype=np.float64)
                #self.BBH_q = np.array([],dtype=np.float64)
                self.m2 = np.array([],dtype=np.float64)
                self.dir_dec = np.array([],dtype=np.float64)
                self.dir_ra = np.array([],dtype=np.float64)
                #self.merger_gpstime = np.array([],dtype=np.float64)
                self.ori_coa = np.array([],dtype=np.float64)
                self.ori_inc = np.array([],dtype=np.float64)
                self.ori_la = np.array([],dtype=np.float64)
                self.SNR = np.array([],dtype=np.float64)
                self.SNR_corr = np.array([],dtype=np.float64)  #How much Signal was used for SNR and corrects for that factor.
                self.detection = np.array([],dtype=np.bool)
                self.spin1 = np.array([], dtype=np.float64)    #in spherical coord (randomnumber check)
                self.spin2 = np.array([], dtype=np.float64)
                self.wavegen_problem_spinz = []
                self.wavegen_problem = []
                self.f_lower = np.float64() #or array
                self.delta_t = np.float64() #or array
                self.f_final = np.float64() #or array
                self.delta_f = np.float64() #or array
        setattr(self, name, Base_Carrier())
        self.merger_species[name] = getattr(self, name) 


class saved_func():
    def __init__(self):
        self.max_z = 0
        self.num_points = 0
        self.function_groups = {}

    def init_function_groups(self, name):
        class Base_Carrier3:
            def __init__(self):
                self.name = name
                self.low_localrate_fullpop4 = 0
                self.den_dstarform_low_fullpop4 = 0
                self.cum_dstarform_low_fullpop4 = 0
                self.low_localrate_bgp = 0
                self.den_dstarform_low_bgp = 0
                self.cum_dstarform_low_bgp = 0

                self.med_localrate_fullpop4 = 0
                self.den_dstarform_med_fullpop4 = 0
                self.cum_dstarform_med_fullpop4 = 0
                self.med_localrate_bgp = 0
                self.den_dstarform_med_bgp = 0
                self.cum_dstarform_med_bgp = 0

                self.high_localrate_fullpop4 = 0
                self.den_dstarform_high_fullpop4 = 0
                self.cum_dstarform_high_fullpop4 = 0
                self.high_localrate_bgp = 0
                self.den_dstarform_high_bgp = 0
                self.cum_dstarform_high_bgp = 0
        setattr(self, name, Base_Carrier3())
        self.function_groups[name] = getattr(self, name) 
