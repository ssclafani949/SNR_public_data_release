import os, sys
import matplotlib.pyplot as plt
from tqdm import tqdm
sys.path.insert(0, './skyllh')

from skyllh.core.utils.analysis import *
from skyllh.core.timing import TimeLord

from skyllh.core.config import Config
import numpy as np

import argparse


def get_sens(ra, dec, gamma, cutoff, nsigma):
    cfg = Config()

    from skyllh.datasets.i3.PublicData_10y_ps import create_dataset_collection

    dsc = create_dataset_collection(
        cfg=cfg,
        base_path='/home/ssclafani/publicdata/')

    datasets = dsc['IC40', 'IC59', 'IC79', 'IC86_I', 'IC86_II-VII']

    from skyllh.analyses.i3.publicdata_ps.time_integrated_ps import create_analysis
    from skyllh.core.source_model import PointLikeSource

    source = PointLikeSource(ra=np.deg2rad(ra), dec=np.deg2rad(dec))
    print('Loading analysis')

    if cutoff == np.inf:
        print('No Cutoff')
        ana = create_analysis(cfg=cfg, datasets=datasets, source=source, 
                              gamma_min = 1, gamma_max = 4, refplflux_gamma=gamma)
    else:
        print('Cutoff')
        ana = create_analysis(cfg=cfg, datasets=datasets, 
                        source=source, gamma_min = 1, gamma_max = 4, 
                        refplflux_gamma=gamma, refplflux_Ec=cutoff*1000)
        print(f'Cutoff {cutoff} TeV')

    events_list = [ data.exp for data in ana.data_list ]
    ana.initialize_trial(events_list)
    from skyllh.core.random import RandomStateService
    rss = RandomStateService(seed=1)
    tl = TimeLord()
    print('Calculating Sens')

    if nsigma == 0:
        mu, mu_err = estimate_sensitivity(ana, rss, mu_range=[0, 50],eps_p =0.05, tl=tl)
    else:
        import scipy.stats
        h0_ts_quantile = scipy.stats.norm.sf(nsigma)
        print(h0_ts_quantile)
 
        mu, mu_err = estimate_discovery_potential(ana=ana, 
                        h0_ts_quantile = h0_ts_quantile, 
                        rss= rss, 
                        mu_range=[0,50],
                        eps_p =.03, 
                        tl=tl)
    print(mu)
    print(mu_err)
    
    sens_flux = ana.calculate_fluxmodel_scaling_factor(mu, (mu, gamma))
    print(f'{sens_flux} 1/GeV 1/s 1/cm^2 at 1TeV')
    print(f'{sens_flux*1000} 1/TeV 1/s 1/cm^2 at 1TeV')

    return mu, sens_flux

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--ra', type=float, default = 0, help='Right Ascenscion in degrees')
    parser.add_argument('--dec', type = float, default = 0, help='Declination in degrees')
    parser.add_argument('--gamma', type = float, default =2.0, help='Spectral Index')
    parser.add_argument('--cutoff', type = float, default=np.inf, help='Cutoff in TeV')
    parser.add_argument('--nsigma', type = float, default=0, 
        help='Calculate Discovery Potential for this significance, 0=Sensitivity')
    args = parser.parse_args()
    print(args)
    mu, sens_flux = get_sens(args.ra, args.dec, args.gamma, args.cutoff, args.nsigma)
