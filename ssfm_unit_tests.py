import os
import sys

import numpy as np

from ssfm_functions import *
from scipy.special import airy
from scipy.optimize import fsolve

import numpy.typing as npt

import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['figure.dpi'] = 200
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False
rcParams['lines.linewidth'] = 3




def gaussian_pulse_with_beta_2_only(time_s: npt.NDArray[float],
                                    duration_s: float,
                                    amplitude_sqrt_W: float,
                                    beta2_s2_per_m: float,
                                    distance_m: float) -> npt.NDArray[complex]:
    """
    Analytical solution for propagating a Gaussian pulse through a fiber with
    only 2nd order dispersion. Useful for unit-testing and comparing
    with numerical results.

    Parameters
    ----------
    time_s : npt.NDArray[float]
        Time in seconds.
    duration_s : float
        Duration of Gaussian pulse in seconds.
    amplitude_sqrt_W : float
        Gaussian pulse amplitude in sqrt(W).
    beta2_s2_per_m : float
        Fiber dispersion in s^2/m.
    distance_m : float
        Fiber length in m.

    Returns
    -------
    npt.NDArray[complex]
        Gaussian pulse after propagating distance_m through fiber with beta_2.

    """

    sigma = np.sqrt(duration_s**2 - 1j*beta2_s2_per_m*distance_m)

    front_factor = duration_s/sigma
    exponential_factor = np.exp(-0.5*(time_s/sigma)**2)

    return amplitude_sqrt_W*front_factor*exponential_factor


def gaussian_pulse_with_beta_3_only(time_s: npt.NDArray[float],
                                    duration_s: float,
                                    amplitude_sqrt_W: float,
                                    beta3_s3_per_m: float,
                                    distance_m: float) -> npt.NDArray[complex]:
    """
    Analytical solution for propagating a Gaussian pulse through a fiber with
    only 3rd order dispersion. Useful for unit-testing and comparing
    with numerical results.

    Parameters
    ----------
    time_s : npt.NDArray[float]
        Time in seconds.
    duration_s : float
        Duration of Gaussian pulse in seconds.
    amplitude_sqrt_W : float
        Gaussian pulse amplitude in sqrt(W).
    beta3_s3_per_m : float
        Fiber dispersion in s^3/m.
    distance_m : float
        Fiber length in m.

    Returns
    -------
    npt.NDArray[complex]
        Gaussian pulse after propagating distance_m through fiber with beta_3.

    """
    p = duration_s/np.sqrt(2)
    b = beta3_s3_per_m*distance_m/(2*p**3.0)

    front_factor = 2*np.sqrt(np.pi)/np.abs(b)**(1.0/3.0)
    exponential_factor = np.exp( (2*p-3*b*time_s)/(3*p*b**2) )

    airy_arg = (p-b*time_s)/(p*np.abs(b)**(4.0/3.0))

    airy_output = airy(airy_arg)[0]




    return amplitude_sqrt_W*front_factor*exponential_factor*airy_output


def self_steepening_pulse(time_freq: TimeFreq,
                          duration_s: float,
                          amplitude_sqrt_W: float,
                          gamma_per_W_m: float,
                          distance_m: float)-> npt.NDArray[complex]:

    w0 = time_freq.center_frequency_Hz*2*np.pi
    s=1/w0/duration_s

    tau = time_freq.t_s()/duration_s
    P_max = amplitude_sqrt_W**2
    L_NL = 1/gamma_per_W_m/P_max

    Z = distance_m/L_NL
    print(s)
    print(f"{Z = }")
    def f(I,tau=tau,s=s,Z=Z):
        return np.exp(-(tau - 3*s*I*Z)**2)-I



    I_0 = np.exp(-0.5*tau**2)

    print("Starting fsolve")
    I_sol=fsolve(f,I_0)



    return I_sol









def unit_test_saveload_TimeFreq(show_plot_flag = False):
    """
    Unit test for saving and loading TimeFreq class from previous run.

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for saving/loading TimeFreq only!")

    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=False)


    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0  # dB/m
    beta_list = [0,-25.66e-37]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 0  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**0

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=False)

    fiber_list = [fiber_test]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)



    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    describe_input_signal_flag=False,
                                    FFT_tol=test_FFT_tol)



    exp_name = f"unit_test_TimeFreq"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )


    path_to_json = os.path.join(ssfm_result_list[0].dirs[1],'run_info.json') 
    input_signal_loaded = load_input_signal_from_json(path_to_json)

    assert input_signal_loaded.time_freq == time_freq_test
    print("Successfully saved and reloaded TimeFreq!")


def unit_test_saveload_FiberLink(show_plot_flag = False):
    """
    Unit test for saving and loading FiberLink class from previous run.

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for saving/loading FiberLink only!")

    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=False)


    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = -0.22/1e3  # dB/m
    beta_list = [-21e-27,
                 -25.66e-37,
                 25.66e-47,
                 25.66e-57,
                 25.66e-67,
                 25.66e-77,
                 25.66e-87]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 1e-3  # 1/W/m
    length_test = 100e3  # m
    number_of_steps = 2**5


    fiber_test_1 = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=True,
        raman_model=None,
        input_atten_dB=1,
        input_amp_dB=1.0,
        input_noise_factor_dB=-10,
        input_filter_center_freq_and_BW_Hz_lists= [ [193.2e12,193.0e12],[40e9,20e9] ],
        output_filter_center_freq_and_BW_Hz_lists=[ [193.3e12,194.0e12],[50e9,20e9]  ],
        input_disp_comp_s2=-0.5*beta_list[0]*length_test*0.5,
        output_atten_dB=1.0,
        output_amp_dB=24,
        output_noise_factor_dB=-10,
        output_disp_comp_s2=-0.5*beta_list[0]*length_test*0.5,
        describe_fiber_flag=False)

    fiber_test_2 = FiberSpan(
        length_test/2,
        number_of_steps/2,
        gamma_test/2,
        list(np.array(beta_list)/2),
        alpha_test/2,
        use_self_steepening_flag=False,
        raman_model=None,
        input_atten_dB=1/2,
        input_amp_dB=1.0/2,
        input_noise_factor_dB=-10/2,
        output_atten_dB=1.0/2,
        input_filter_center_freq_and_BW_Hz_lists= [ [193.2e12,193.0e12],[30e9,20e9] ],
        output_filter_center_freq_and_BW_Hz_lists=[ [193.3e12,194.0e12],[20e9,20e9]  ],
        output_amp_dB=24/2,
        output_noise_factor_dB=-10/2,
        describe_fiber_flag=False)

    fiber_test_3 = FiberSpan(
        length_test/3,
        number_of_steps/4,
        gamma_test/3,
        list(np.array(beta_list)/3),
        alpha_test/3,
        use_self_steepening_flag=True,
        raman_model=None,
        input_atten_dB=1/3,
        input_amp_dB=1.0/3,
        input_noise_factor_dB=-10/3,
        input_filter_center_freq_and_BW_Hz_lists= [ [193.4e12,193.0e12],[43e9,20e9] ],
        output_filter_center_freq_and_BW_Hz_lists=[ [193.3e12,192.0e12],[50e9,21e9]  ],
        output_atten_dB=1.0/3,
        output_amp_dB=24/3,
        output_noise_factor_dB=-10/3,
        describe_fiber_flag=False)

    fiber_list = [fiber_test_1,fiber_test_2,fiber_test_3]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)



    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)



    exp_name = f"unit_test_FiberLink"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )



    path_to_json = os.path.join(ssfm_result_list[0].dirs[1],'run_info.json') 
    fiber_link_loaded = load_fiber_link_from_json(path_to_json)

    assert fiber_link == fiber_link_loaded

    print("Successfully saved and reloaded FiberLink!")

def unit_test_saveload_InputSignal(show_plot_flag = False):
    """
    Unit test for saving and loading InputSignal class from previous run.

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for saving/loading InputSignal only!")
    np.random.seed(123)
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=show_plot_flag)


    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0  # dB/m
    beta_list = [0,-25.66e-37]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 0  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**0

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=False)

    fiber_list = [fiber_test]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)



    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    time_offset_s=test_duration_s/3,
                                    freq_offset_Hz=10e9,
                                    chirp=1,
                                    phase_rad=pi,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)


    exp_name = f"unit_test_InputSignal_gauss"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )



    path_to_json = os.path.join(ssfm_result_list[0].dirs[1],'run_info.json') 
    input_signal_loaded = load_input_signal_from_json(path_to_json)

    field_diff_value = compare_field_energies(input_signal_loaded.pulse_field,
                                              test_input_signal.pulse_field)
    assert field_diff_value==0.0, f"""ERROR: {field_diff_value = }
    but should be zero when reloading Gaussian input signal!!!"""

    print("Successfully saved and reloaded InputSignal for Gaussian signal!")
    print(" ")

    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    "random",
                                    time_offset_s=test_duration_s/3,
                                    freq_offset_Hz=10e9,
                                    chirp=1,
                                    phase_rad=pi,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)


    exp_name = f"unit_test_InputSignal_random"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )

    path_to_json = os.path.join(ssfm_result_list[0].dirs[1],'run_info.json') 

    input_signal_loaded = load_input_signal_from_json(path_to_json)

    if show_plot_flag:
        fig,ax = plt.subplots(dpi=250)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(test_input_signal.pulse_field))
        ax.plot(time_freq_test.t_s()/1e-9,get_power(input_signal_loaded.pulse_field))
        ax.set_xlim(-0.1,0.1)
        plt.show()


    field_diff_value = compare_field_energies(input_signal_loaded.pulse_field,
                                              test_input_signal.pulse_field)
    assert field_diff_value<2e-30, f"""ERROR: {field_diff_value = }
    but should be <2e-30 when reloading random input signal!!!"""

    print("Successfully saved and reloaded InputSignal for Random signal!")




def unit_test_fft(show_plot_flag=False):

    N=2**15
    dt=1e-12
    time_freq=TimeFreq(number_of_points=N,
                       time_step_s=dt,
                       center_frequency_Hz=FREQ_1550_NM_HZ)

    input_signal=InputSignal(time_freq=time_freq,
                duration_s=1e-9,
                amplitude_sqrt_W=1,
                pulse_type="sinc",
                FFT_tol=1e-6
                )

    result=get_pulse_from_spectrum(input_signal.time_freq.f_rel_Hz(),
                            get_spectrum_from_pulse(time_s=input_signal.time_freq.t_s(),
                                                    pulse_field=input_signal.pulse_field,FFT_tol=1e-6),FFT_tol=1e-6) 

    if show_plot_flag:
        fig,ax=plt.subplots()
        ax.plot(time_freq.t_s(),np.real(input_signal.pulse_field),linewidth=10)
        ax.plot(time_freq.t_s(),np.imag(input_signal.pulse_field),linewidth=8)
            
        ax.plot(time_freq.t_s(),np.real(result),linewidth=6)
        ax.plot(time_freq.t_s(),np.imag(result),linewidth=4)
        ax.set_xlim(-2e-9,2e-9)
        plt.show()    

    normalized_energy_diff = compare_field_energies(result,
                                                    input_signal.pulse_field)
    assert normalized_energy_diff<1.0328933790511117e-30, f"""ERROR: Normalized energy
    difference between iFFT(FFT(sinc pulse)) and original sinc pulse is
    {normalized_energy_diff =}, but it should be less than or equal to 1.0328933790511117e-30.
    Unit test for FFT and iFFT FAILED!!!"""    

    print("Unit test for FFT and iFFT PASSED!!!")
    print(" ")

def unit_test_beta2(show_plot_flag=False):
    """
    Unit test comparing the theoretical and numerical effects of dispersion
    with negative beta2 on a Gaussian puls.

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for dispersion with beta2 only!")
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=False)

    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0  # dB/m
    beta_list = [-10.66e-26]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 0  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**10

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=False)

    fiber_test_one_step = FiberSpan(
        length_test,
        1,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=False)




    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)


    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_test,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=f"unit_test_beta2"
    )
    
    ssfm_result_list_one_step = SSFM(
        fiber_test_one_step,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=f"unit_test_beta2_one_step"
    )

    final_pulse = ssfm_result_list[0].pulse_matrix[-1,:]
    final_pulse_one_step = ssfm_result_list_one_step[0].pulse_matrix[-1,:]

    theoretical_final_pulse = gaussian_pulse_with_beta_2_only(time_freq_test.t_s(),
                                    test_duration_s,
                                    test_amplitude, 
                                    beta_list[0],
                                    length_test)


    if show_plot_flag:
        fig,ax=plt.subplots(dpi=250)
        #ax.plot(time_freq_test.t_s()/1e-9,get_power(test_input_signal.pulse_field),label = "Initial pulse",linewidth=10)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse),label = "Final pulse numerical",linewidth=8)
        #ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse_one_step),label = "Final pulse numerical, one step",linewidth=6)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(theoretical_final_pulse),label = "Final pulse theoretical",linewidth=4)
        ax.set_xlim(-0.2,0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        plt.show()

        fig,ax=plt.subplots(dpi=250)
        #ax.plot(time_freq_test.t_s()/1e-9,get_power(test_input_signal.pulse_field),label = "Initial pulse",linewidth=10)
        ax.plot(time_freq_test.t_s()/1e-9,np.real(final_pulse),label = "Real Final pulse numerical",linewidth=8)
        ax.plot(time_freq_test.t_s()/1e-9,np.imag(final_pulse),label = "Imag Final pulse numerical",linewidth=8)
        ax.plot(time_freq_test.t_s()/1e-9,np.real(theoretical_final_pulse),label = "Real Final pulse theoretical",linewidth=6)
        ax.plot(time_freq_test.t_s()/1e-9,np.imag(theoretical_final_pulse),label = "Imag Final pulse theoretical",linewidth=6)
        ax.plot(time_freq_test.t_s()/1e-9,np.real(final_pulse_one_step),label = "Real Final pulse numerical one step",linewidth=4)
        ax.plot(time_freq_test.t_s()/1e-9,np.imag(final_pulse_one_step),label = "Imag Final pulse numerical one step",linewidth=4)
                
        ax.set_xlim(-0.2,0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        plt.show()

        fig,ax=plt.subplots(dpi=250)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse-theoretical_final_pulse),label = "Final pulse - theoretical",linewidth=8)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse_one_step-theoretical_final_pulse),label = "Final pulse one step - theoretical",linewidth=6)
                
        ax.set_xlim(-0.2,0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        plt.show()

    normalized_energy_diff = compare_field_energies(final_pulse,
                                                    theoretical_final_pulse)
    assert normalized_energy_diff<7.06e-6, f"""ERROR: Normalized energy
    difference between numerical and theoretical pulses is
    {normalized_energy_diff =}, but it should be less than or equal to 7.06e-6.
    Unit test for dispersion with beta2 only FAILED!!!"""

    normalized_energy_diff_one_step = compare_field_energies(final_pulse_one_step,
                                                    theoretical_final_pulse)
    assert normalized_energy_diff_one_step<7.06e-6, f"""ERROR: Normalized energy
    difference between numerical solution with 1 step and theoretical pulses is
    {normalized_energy_diff =}, but it should be less than or equal to 7.06e-6.
    Unit test for dispersion with beta2 only FAILED!!!"""


    print("Unit test for dispersion with beta2 only SUCCEEDED!")
    print("  ")

def unit_test_beta3(show_plot_flag=False):
    """
    Unit test comparing the theoretical and numerical effects of dispersion
    with negative beta3 on a Gaussian puls.

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for dispersion with beta3 only!")
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=show_plot_flag)


    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0  # dB/m
    beta_list = [0,-25.66e-37]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 0  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**10

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=show_plot_flag)

    fiber_list = [fiber_test]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)



    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)

    theoretical_final_pulse = gaussian_pulse_with_beta_3_only(time_freq_test.t_s(),
                                    test_duration_s,
                                    test_amplitude, beta_list[1],
                                    length_test)

    exp_name = f"unit_test_beta3"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )
    final_pulse = ssfm_result_list[0].pulse_matrix[-1,:]



    if show_plot_flag:
        fig,ax=plt.subplots(dpi=250)
        #ax.plot(time_freq_test.t/1e-9,get_power(test_input_signal.pulse_field),label = "Initial pulse")
        ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse),label = "Final pulse numerical")
        ax.plot(time_freq_test.t_s()/1e-9,get_power(theoretical_final_pulse),label = "Final pulse theoretical")
        ax.set_xlim(-0.5,0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.3),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        plt.show()

    normalized_energy_diff = compare_field_energies(final_pulse,
                                                    theoretical_final_pulse)

    assert normalized_energy_diff<8.0e-6, f"""ERROR: Normalized energy
    difference between numerical and theoretical pulses is
    {normalized_energy_diff =}, but it should be less than or equal to 8.0e-06.
    Unit test for dispersion with beta3 only FAILED!!!"""

    print("Unit test for dispersion with beta3 only SUCCEEDED!")
    print("  ")



def unit_test_nothing(show_plot_flag=False):
    print("  ")
    print("Doing unit test for fiber with no dispersion or nonlinearity and checking that input == output!")
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=show_plot_flag)

    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "square"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0  # dB/m
    beta_list = [0]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 0  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**0

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=show_plot_flag)

    fiber_list = [fiber_test]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)



    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)


    exp_name = f"unit_test_nothing"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )
    final_pulse = ssfm_result_list[0].pulse_matrix[-1,:]
    initial_pulse = np.copy(ssfm_result_list[0].pulse_matrix[0,:])




    if show_plot_flag:
        fig,ax=plt.subplots(dpi=250)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(initial_pulse),label = "Initial pulse")
        ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse),label = "Final pulse ")
        ax.set_xlim(-2*test_duration_s/1e-9,2*test_duration_s/1e-9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        plt.show()

        fig,ax=plt.subplots(dpi=250)
        ax.plot(time_freq_test.t_s()/1e-9,np.real(initial_pulse),label = "Real Initial pulse",linewidth=10)
        ax.plot(time_freq_test.t_s()/1e-9,np.imag(initial_pulse),label = "Imag Initial pulse",linewidth=8)
        
        ax.plot(time_freq_test.t_s()/1e-9,np.real(final_pulse),label = "Real Final pulse",linewidth=6)
        ax.plot(time_freq_test.t_s()/1e-9,np.imag(final_pulse),label = "Imag Final pulse",linewidth=4)
        ax.set_xlim(-2*test_duration_s/1e-9,2*test_duration_s/1e-9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        plt.show()




    normalized_energy_diff = compare_field_energies(final_pulse,
                                                    initial_pulse)

    error_tol = 2e-24
    assert normalized_energy_diff<error_tol, f"""ERROR: Normalized energy
    difference between numerical and initial pulses is
    {normalized_energy_diff =}, but it should be less than or equal to {error_tol = }.
    Unit test for fiber with no dispersion or nonlinearity FAILED!!!"""

    print("Unit test for fiber with no dispersion or nonlinearity SUCCEEDED!")
    print("  ")



def unit_test_SPM(show_plot_flag=False):
    print("  ")
    print("Doing unit test for nonlinear with gamma only!")
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 15  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=show_plot_flag)

    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0  # dB/m
    beta_list = [0]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 10e-3  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**10

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=show_plot_flag)

    fiber_list = [fiber_test]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)



    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)


    exp_name = f"unit_test_SPM"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=exp_name
    )
    final_pulse = ssfm_result_list[0].pulse_matrix[-1,:]
    initial_pulse = np.copy(ssfm_result_list[0].pulse_matrix[0,:])
    nonlinear_factor = np.exp(1j*
                              gamma_test*
                              length_test*
                              get_power(initial_pulse))
    theoretical_final_pulse = initial_pulse* nonlinear_factor


    if show_plot_flag:
        fig,ax=plt.subplots(dpi=250)
        ax.plot(time_freq_test.t_s()/1e-9,get_power(final_pulse),label = "Final pulse numerical")
        ax.plot(time_freq_test.t_s()/1e-9,get_power(theoretical_final_pulse),label = "Final pulse theoretical")
        ax.set_xlim(-0.5,0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.3),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        plt.show()

        fig,ax=plt.subplots(dpi=250)
        ax.plot(time_freq_test.f_rel_Hz()/1e12,get_power(get_spectrum_from_pulse(time_freq_test.t_s(), final_pulse) ),label = "Final spectrum numerical")
        ax.plot(time_freq_test.f_rel_Hz()/1e12,get_power(get_spectrum_from_pulse(time_freq_test.t_s(), theoretical_final_pulse)),label = "Final spectrum theoretical")
        ax.set_xlim(-0.5,0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.3),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        plt.show()


    normalized_energy_diff = compare_field_energies(final_pulse,
                                                    theoretical_final_pulse)

    error_tol = 2e-24
    assert normalized_energy_diff<error_tol, f"""ERROR: Normalized energy
    difference between numerical and theoretical pulses is
    {normalized_energy_diff =}, but it should be less than or equal to {error_tol = }.
    Unit test for gamma only FAILED!!!"""

    print("Unit test for nonlinearity with gamma only SUCCEEDED!")
    print("  ")

def unit_test_self_steepening(show_plot_flag=False):
    """
    Unit test comparing the theoretical and numerical effects of
    self-steepening with no dispersion or attenuation.

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for self steepening only!")
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    Trange = 0.68e-12
    N = 2 ** 10  # Number of points
    dt = Trange/N  # Time resolution [s]

    centerFreq_test = FREQ_CENTER_C_BAND_HZ*4
    centerWavelength = freq_to_wavelength(centerFreq_test)  # laser wl in m

    time_freq_test = TimeFreq(N,
                              dt,
                              centerFreq_test,
                              describe_time_freq_flag=show_plot_flag)

    beta_list = [0.0]

    fiber_diameter = 9e-6  # m
    n2_silica = 30e-21  # m**2/W

    #
    gamma_test = get_gamma_from_fiber_params(
        centerWavelength, n2_silica, fiber_diameter)

    #  Initialize fibers
    alpha_test = 0

    number_of_steps = 2**9
    test_duration_s = 2.0540097191959133e-14
    length_test = 8
    spanloss = alpha_test * length_test

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=True,
        describe_fiber_flag=show_plot_flag)

    fiber_list = [fiber_test]
    fiber_link = FiberLink(fiber_list)

    # Set up signal
    test_FFT_tol = 1e-3
    test_pulse_type = "gauss"
    test_amplitude_sqrt_W = 12.77595660095293

    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude_sqrt_W,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)

    #Choice of length, duration and power should ensure s=0.01 and Z=10
    #to match fig. 4.19 in Agrawal.
    print("Starting theoretical ss pulse.")
    theoretical_final_pulse=self_steepening_pulse(time_freq_test,
                              test_duration_s,
                              test_amplitude_sqrt_W,
                              gamma_test,
                              length_test)

    theoretical_final_pulse=np.abs(theoretical_final_pulse)
    theoretical_final_pulse=np.sqrt(theoretical_final_pulse)
    expName = "unit_test_self_steepening"

    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=False,
        experiment_name=expName
    )
    final_pulse = ssfm_result_list[0].pulse_matrix[-1,:]
    initial_pulse = ssfm_result_list[0].pulse_matrix[0,:]



    if show_plot_flag:
        fig,ax=plt.subplots(dpi=250)
        ax.plot(time_freq_test.t_s()/test_duration_s,get_power(final_pulse)/test_amplitude_sqrt_W**2,label = "Final pulse numerical")
        ax.plot(time_freq_test.t_s()/test_duration_s,get_power(theoretical_final_pulse),label = "Final pulse theoretical")
        ax.plot(time_freq_test.t_s()/test_duration_s,get_power(initial_pulse)/test_amplitude_sqrt_W**2,alpha=0.4,label = "Initial pulse")
        ax.set_xlim(-3*test_duration_s/test_duration_s,3*test_duration_s/test_duration_s)
        ax.set_ylim(0,1.02)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.3),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        plt.show()



    normalized_energy_diff = compare_field_energies(np.abs(final_pulse/test_amplitude_sqrt_W),
                                                    theoretical_final_pulse)

    assert normalized_energy_diff<8.12e-07, f"""ERROR: Normalized energy
    difference between numerical and theoretical pulses is
    {normalized_energy_diff =}, but it should be less than or equal to 8.12e-07.
    Unit test for self-steepening only FAILED!!!"""

    print("Unit test for dispersion with self-steepening only SUCCEEDED!")
    print("  ")


def unit_test_photon_number_conservation_no_raman(show_plot_flag=False):
    """
    Unit test comparing the "photon number" before and after a fiber without
    attenuation or gain. This should be conserved!

    Parameters
    ----------
    show_plot_flag : Bool, optional
        Flag to toggle shoing graph comparing theoretical to numerical results.
        The default is False.

    Returns
    -------
    None.

    """
    print("  ")
    print("Doing unit test for photon number conservation with no Raman!")
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 14  # Number of points
    dt = 100e-15  # Time resolution [s]

    center_freq_test = FREQ_1550_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(N,
                              dt,
                              center_freq_test,
                              describe_time_freq_flag=show_plot_flag)

    # Set up signal
    test_FFT_tol = 1e-3
    test_amplitude = 10.0
    test_pulse_type = "gaussian"
    test_amplitude = 0.25
    test_duration_s = 12e-12

    alpha_test = 0# dB/m
    beta_list = [-10.66e-26,10.66e-36]  # [s^2/m,s^3/m,...]  s^(entry+2)/m
    gamma_test = 1e-2  # 1/W/m
    length_test = 12e3  # m
    number_of_steps = 2**9

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=False,
        describe_fiber_flag=False)




    fiber_list = [fiber_test]  # ,fiber_test_2
    fiber_link = FiberLink(fiber_list)


    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude,
                                    test_pulse_type,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False)

    f = time_freq_test.f_abs_Hz()

    initial_photon_number = get_photon_number(f,
                                        test_input_signal.spectrum_field.reshape(1,-1))[-1]




    exp_name = f"photon_number_test"
    # Run SSFM
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=show_plot_flag,
        experiment_name=exp_name    )

    final_photon_number = get_photon_number(f,
                                            ssfm_result_list[-1].spectrum_field_matrix)[-1]
    assert np.isclose(initial_photon_number ,
                      final_photon_number,
                      rtol=4e-8,
                      atol=1e-100), f"""ERROR: {initial_photon_number = } but
    {final_photon_number = }. Should be conserved in a fiber with zero
    gain or loss!"""
    print("Unit test for photon number conservation without Raman SUCCEEDED!")
    print("  ")



def ssfm_with_everything(show_plot_flag = False):

    print("  ")
    print("Doing unit test for everything!")

    reference_energy_J = 1.1548029178140466e-11#  Old value before half-step bug fix = 1.1544135015147303e-11

    np.random.seed(123)


    os.chdir(os.path.realpath(os.path.dirname(__file__)))
    os.chdir(os.path.realpath(os.path.dirname(__file__)))

    N = 2 ** 14  # Number of points
    dt = 1.8e-15  # Time resolution [s]

    center_freq_test = FREQ_1060_NM_HZ  # FREQ_CENTER_C_BAND_HZ
    time_freq_test = TimeFreq(number_of_points=N,
                              time_step_s=dt,
                              center_frequency_Hz=center_freq_test)







    # Set up signal
    test_FFT_tol = 1e-2
    test_amplitude_sqrt_W = np.sqrt(50)
    test_pulse_type = "sech"
    test_duration_s = 0.1667895841606626e-12
    test_freq_offset_Hz = 0


    test_input_signal = InputSignal(time_freq_test,
                                    test_duration_s,
                                    test_amplitude_sqrt_W,
                                    test_pulse_type,
                                    freq_offset_Hz=test_freq_offset_Hz,
                                    FFT_tol=test_FFT_tol,
                                    describe_input_signal_flag=False
                                    )







    alpha_test = -0.3#-0.22/1e3  # dB/m



    beta_list = [-3.051721e-27,
                  7.29029e-41,
                  -1.08817e-55,
                  2.8940999999999862e-70,
                  4.8348e-89,
                  -1.1464e-113,
                  1.8802e-128,
                  -1.5054e-143]  # [s^2/m,s^3/m,...]  s^(entry+2)/m


    gamma_test = 0.09# 1*1e-3  # 1/W/m

    length_test = 5  # m
    number_of_steps = 2**10

    fiber_test = FiberSpan(
        length_test,
        number_of_steps,
        gamma_test,
        beta_list,
        alpha_test,
        use_self_steepening_flag=True,
        raman_model="agrawal")



    fiber_list = [fiber_test]
    fiber_link = FiberLink(fiber_list)

    exp_name='all_effects_unit_test'
    ssfm_result_list = SSFM(
        fiber_link,
        test_input_signal,
        show_progress_flag=True,
        experiment_name=exp_name
    )

    final_energy_J = get_energy(time_freq_test.t_s(), ssfm_result_list[0].pulse_matrix[-1,:])

    test_passed_flag = np.isclose(final_energy_J ,
                      reference_energy_J,
                      rtol=4e-8,
                      atol=1e-100)

    if test_passed_flag:
        print("Unit test for all effects SUCCEEDED!")
        return test_passed_flag

    else:
        print(f"""ERROR: {final_energy_J = } but {reference_energy_J = }!""")
        return False


def unit_tests_saveload(show_plot_flag = False):

    unit_test_saveload_FiberLink(show_plot_flag =show_plot_flag)
    unit_test_saveload_TimeFreq(show_plot_flag =show_plot_flag)
    unit_test_saveload_InputSignal(show_plot_flag =show_plot_flag)

def unit_tests_dispersion(show_plot_flag=False):


    unit_test_beta2(show_plot_flag=show_plot_flag)
    unit_test_beta3(show_plot_flag=show_plot_flag)


def unit_tests_nonlinear(show_plot_flag=False):
    unit_test_photon_number_conservation_no_raman(show_plot_flag)

    unit_test_SPM(show_plot_flag)
    unit_test_self_steepening(show_plot_flag)

def run_all_unit_tests(show_plot_flag = False):
    """
    This master function first runs a split step simulation where all linear and nonlinear effects 
    are present and compares the output to a hard-coded result calculated previously. If the two
    agree, the test suite passes. Otherwise, more granular tests that simulate different effects
    in isolation are run to narrow down the source of the error. 

    Args:
        show_plot_flag (bool, optional): _description_. Defaults to False.
    """
    print("  ")
    print("Running all unit tests !!! ")
    print("  ")


    #Test basic functionality like FFT, iFFT, saving and loading data etc.
    unit_test_fft(show_plot_flag=show_plot_flag)
    unit_test_nothing(show_plot_flag=show_plot_flag)
    unit_tests_saveload(show_plot_flag=show_plot_flag)

    #Test individual dispersion and nonlinear effects as well as all of them together.
    unit_tests_dispersion(show_plot_flag=show_plot_flag)
    unit_tests_nonlinear(show_plot_flag=show_plot_flag)
    all_effects_test_flag = ssfm_with_everything(show_plot_flag=show_plot_flag)


    if all_effects_test_flag:
        print("  ")
        print("All unit tests succeeded!!! ")
        print("  ")

       

if __name__ == "__main__":
    run_all_unit_tests(show_plot_flag=False)
