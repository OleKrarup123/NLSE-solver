import sys
sys.path.append('../') #Makes sure that this script can find the ssfm code. 
from ssfm_functions import *
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['figure.dpi'] = 200
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False
rcParams['lines.linewidth'] = 3


def dw_with_beta3():





    input_signal=input_signal_from_SC_paper #Load built-in input signal from the paper

    fiber=FiberSpan(length_m=fiber_from_SC_paper.length_m,
                    number_of_steps=fiber_from_SC_paper.number_of_steps,
                    gamma_per_W_per_m=fiber_from_SC_paper.gamma_per_W_per_m,
                    beta_list=fiber_from_SC_paper.beta_list[0:2],
                    alpha_dB_per_m=fiber_from_SC_paper.alpha_dB_per_m)

    fiber.plot_beta2_versus_freq()



    #Run simulation
    ssfm_result_list = SSFM(
        fiber=fiber,
        input_signal=input_signal,
        show_progress_flag=False,
        experiment_name='dw_with_beta3'
    )




    dB_cutoff = -40
    plot_pulse_matrix(ssfm_result_list=ssfm_result_list,dB_cutoff=dB_cutoff,nrange=2000)
    plot_spectrum_matrix(ssfm_result_list=ssfm_result_list,dB_cutoff=dB_cutoff,nrange=2000)



if __name__ == "__main__":
    dw_with_beta3()