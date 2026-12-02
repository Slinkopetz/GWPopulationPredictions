# GWPopulationPredictions

*Python framework of my Mastersthesis: Predicting Gravitational-Wave Observations for Next-Generation Detectors Based on Current Population Statistics*
---
## Overview
This repository is intended to host the code I have developed as part of my master's thesis at Leibniz University Hannover and the Max Planck Institute for Gravitational Physics (AEI).
The project provides a simulation framework for next-generation ground-based gravitational-wave detectors.
To this end, a population of binary mergers is first generated based on the current population estimates, and the corresponding waveforms are generated and evaluated so that SNR values and signal overlaps can be analyzed.
Further details can be found in my thesis, which will probably be available here after I submit it.

### Disclaimer: 
This work, by its very nature, is based on third-party data. 
The source files that need to be loaded for the program to function can be found in the following.
Apart from the explicit data-reading logic, no other code was incorporated from them.
There is also third-party data in the code, which is cited in its entirety in my master's thesis, and I include comments in the code referencing it.

---
## Repository structure

```text
GWPopulationPredictions/
├── README.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── .gitattributes
├── GWTC4 (D)
│   └── data_release
├── GWTC5 (D)
│   └── popsummary_files
├── PSD_data (D)
│   ├── CE_publicdata
│   ├── ET_publicdata
│   ├── O1_publicdata
│   ├── O3b_H1_publicdata
│   ├── O3b_L1_publicdata
│   ├── O4_publicdata
│   └── O5_publicdata
├── simulation_saved_data
├── py_packages
│   ├── program_data
│   │   └── functions.dill
│   ├── __init__.py
│   ├── initialisation.py
│   ├── cosmology_op.py
│   ├── func_create.py
│   ├── ov_problems.py
│   ├── paper_fun.py
│   ├── PSD_op.py
│   ├── random_number_generator.py
│   ├── saving.py
│   ├── simeval.py
│   ├── unit_tests.py
│   ├── vis_plots.py
│   └── wave_geneval.py
├── MA_GWTC5_BaselineSim_O4_ET_med.py
├── MA_Sim_CE_spop.py
└── MA_Baselinesimplots.ipynb
```
*The simulation program is located in py_packages. The programs `MA_GWTC5_BaselineSim_O4_ET_med.py` and `MA_Sim_CE_spop.py` are two examples of how to run a simulation. `MA_Baselinesimplots.ipynb` is a Jupyter notebook that demonstrates how to analyze the baseline simulations. This evaluation does not include all of the evaluation methods presented in my master's thesis. After a run, the simulation data is saved in `simulatio_saved_data` and can be retrieved again, as shown in the example. The data of the simulations investigated in the master's thesis are also located in this folder.*

## Requirements

This project uses Python (3.12.3) and several scientific computing packages, which can be found in `requirements.txt` along with their version numbers.

Furthermore, this program uses additional third-party data, which is marked with a (D) in the repository structure.
The PSD data must be uploaded to the appropriate folder, and for the population statistics, a corresponding folder containing the respective population data is required (the names of these folders are specified in the repository structure).
It is not necessary to load all of the data, only the data that is to be used.
The following table provides an overview of the data that needs to be loaded.
For more information, I would like to refer to my master's thesis.

| Name | Link |
|---|---|
| CE_publicdata | https://dcc.cosmicexplorer.org/cgi-bin/DocDB/ShowDocument?.submit=Identifier&docid=T2000017&version= (`cosmic_explorer_strain.txt`) |
| ET_publicdata | https://apps.et-gw.eu/tds/?r=14065 |
| O1_publicdata | https://dcc.ligo.org/public/0158/P1900011/001/GWTC1_GW150914_PSDs.dat |
| O3b_H1_publicdata | https://dcc.ligo.org/public/0170/G2001364/001/O3-H1-C01-1262197260.0_sensitivity_strain_asd.txt |
| O3b_L1_publicdata | https://dcc.ligo.org/public/0170/G2001365/001/O3-L1-C01-1262141640.0_sensitivity_strain_asd.txt |
| O4_publicdata | LIGO: https://dcc.ligo.org/public/0180/T2200043/003/aligo_O4high.txt <br> Virgo: https://dcc.ligo.org/public/0180/T2200043/003/avirgo_O4high_NEW.txt <br> KAGRA: https://dcc.ligo.org/public/0180/T2200043/003/kagra_10Mpc.txt|
| O5_publicdata | LIGO: https://dcc.ligo.org/cgi-bin/DocDB/ShowDocument?.submit=Identifier&docid=T2500310&version= <br> Virgo: https://dcc.ligo.org/public/0180/T2200043/003/avirgo_O5low_NEW.txt <br> KAGRA: https://dcc.ligo.org/public/0180/ |
| GWTC4 (Population data of GWTC-4.0) | https://zenodo.org/records/16911563 |
| GWTC5 (Population data of GWTC-5.0) | https://zenodo.org/records/20292639 |


## Usage

The examples already noted in the repository structure illustrate how to start and evaluate a simulation. 
However, the evaluation example does not yet cover all methods.
To get started, you can follow these examples. 
The exact meaning of each parameter is described in detail in my master's thesis.
If the selection of other parameters is desired, I recommend simply checking the implemented models in the code; otherwise, the available model names are already displayed in an error message if an incorrect value is entered.

## References

The most important and relevant publications are listed here:

- [GWTC-4.0: Population Properties of Merging Compact Binaries](https://arxiv.org/abs/2508.18083)
- [GWTC-5.0: Population Properties of Merging Compact Binaries](https://arxiv.org/abs/2605.27226)
- [Impacts of overlapping gravitational-wave signals on the parameter estimation: Toward the search for cosmological backgrounds](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.104.044010)

## Citation

If you use this software in your research, please cite it using the information provided in [`CITATION.cff`](CITATION.cff).

## Contact
For questions or further information, please contact the author ([per-ingmar.schrake@aei.mpg.de](mailto:per-ingmar.schrake@aei.mpg.de)).
