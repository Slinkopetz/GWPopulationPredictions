import dill
import os


def save_as_dill(filename, sim_name):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, '..', 'simulation_saved_data', f'{filename}.dill')
    with open(path, 'wb') as f:
        dill.dump(sim_name, f)

def import_dill(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, '..', 'simulation_saved_data', f'{filename}.dill')
    with open(path, 'rb') as f:
        return dill.load(f)
    
def save_funcs(filename, funcs_name):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, 'program_data', f'{filename}.dill')
    with open(path, 'wb') as f:
        dill.dump(funcs_name, f)

def import_funcs(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, 'program_data', f'{filename}.dill')
    with open(path, 'rb') as f:
        return dill.load(f)