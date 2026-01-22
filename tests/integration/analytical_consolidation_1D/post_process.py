#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#

import terzaghi_analytics
import dolfin
import matplotlib
import numpy
import h5py
import xml.etree.ElementTree as ET
import os

def plot_p_vs_p_analytics(p,t,filename, L, x_loc, load_magnitude, cv , t_init, kmax):
    terzaghi_expr = terzaghi_analytics.TerzaghiExpression(
        p0=load_magnitude, 
        L=L, 
        cv=cv, 
        t=0.0, 
        tstart=t_init, 
        kmax=kmax, 
        degree=2 
    )
    pl_terz = []
    for current_t in t:
        terzaghi_expr.t = current_t
        val = numpy.zeros(1) 
        terzaghi_expr.eval(val, numpy.array(x_loc))
        pl_terz.append(val[0])
    matplotlib.pyplot.figure(figsize=(10, 6))
    matplotlib.pyplot.plot(t, p, 
            label='Model', 
            color='blue', 
            linestyle='-', 
            marker='o', 
            markersize=4)
    matplotlib.pyplot.plot(t, pl_terz, 
            label='Analytical', 
            color='orange', 
            linestyle='--', 
            marker='x', 
            markersize=4)
    matplotlib.pyplot.xlabel('Time (t)')
    matplotlib.pyplot.ylabel('Pressure (Pa)')
    matplotlib.pyplot.legend()
    matplotlib.pyplot.grid(True, linestyle=':', alpha=0.6)
    matplotlib.pyplot.savefig(filename, dpi=300)
    pass

def plot_data(values,t,labels,filename):
    matplotlib.pyplot.figure(figsize=(10, 6))
    # Plot Displacement vs Time
    matplotlib.pyplot.plot(t, values, 
            label='run_terzaghi (U)', 
            color='green', 
            linestyle='-', 
            marker='s', # Using squares to distinguish from the previous plot
            markersize=4)
    matplotlib.pyplot.xlabel(labels[1])
    matplotlib.pyplot.ylabel(labels[0])
    matplotlib.pyplot.legend()
    matplotlib.pyplot.grid(True, linestyle=':', alpha=0.6)
    matplotlib.pyplot.savefig(filename, dpi=300)
    pass

def compute_L2_error(V_p, t, L, load_magnitude, cv , t_init, kmax, xdmf_stem_name, pl_func_name):
    # Setup paths
    xdmf_path = xdmf_stem_name + ".xdmf"
    h5_path = xdmf_stem_name + ".h5"
    # Check files exist
    if not os.path.exists(xdmf_path) or not os.path.exists(h5_path):
        print(f"CRITICAL: Files not found ({xdmf_stem_name}).")
        return
    # 1. Parse the XDMF (XML) file to map Time -> HDF5 Path
    print(f"DEBUG: Parsing XML map from {xdmf_path}...")
    tree = ET.parse(xdmf_path)
    root = tree.getroot()
    # Store found data paths: { time_value: hdf5_internal_path }
    time_to_dataset = {}
    # Loop through all Grid nodes (Time steps)
    # Note: FEniCS generic XDMF structure usually nests Grids. We search recursively.
    for grid in root.findall(".//Grid"):
        # Check if this Grid has a Time stamp
        time_node = grid.find("Time")
        if time_node is None:
            continue
        t_val = float(time_node.get("Value"))
        # Look for the specific Attribute (Field) by Name
        # We assume the user provided name matches exactly (e.g. "liquid_pressure")
        target_attr = None
        for attr in grid.findall("Attribute"):
            if attr.get("Name") == pl_func_name:
                target_attr = attr
                break
        if target_attr is not None:
            # Get the HDF5 path from the DataItem
            # Format is usually: "filename.h5:/Group/Dataset"
            data_item = target_attr.find("DataItem")
            if data_item is not None:
                raw_path = data_item.text.strip()
                # We only need the part after the colon (:)
                if ':' in raw_path:
                    internal_path = raw_path.split(':')[-1]
                    time_to_dataset[t_val] = internal_path
    print(f"DEBUG: Found {len(time_to_dataset)} time steps for variable '{pl_func_name}'.")
    if not time_to_dataset:
        print(f"CRITICAL: Variable '{pl_func_name}' not found in XDMF.")
        # Print available names to help user debug
        available = set(a.get("Name") for a in root.findall(".//Attribute"))
        print(f"Available variables: {available}")
        return
    # 2. Setup FEniCS Functions
    p_theo = dolfin.Function(V_p, name="Analytical Pressure")
    p_num  = dolfin.Function(V_p, name="Numerical Pressure")
    terzaghi_expr = terzaghi_analytics.TerzaghiExpression(
        p0=load_magnitude, L=L, cv=cv, t=0.0, tstart=t_init, kmax=kmax, degree=2
    )
    l2_errors = []
    times_plotted = []
    # 3. Read Data using h5py
    try:
        with h5py.File(h5_path, 'r') as f:
            # We iterate over the requested times 't'
            # We match them to the closest available time in the XDMF map
            sorted_available_times = numpy.sort(list(time_to_dataset.keys()))
            for t_req in t:
                # Find closest time in file (to handle small float rounding diffs)
                # If exact match is expected, you can simplify.
                idx_closest = (numpy.abs(sorted_available_times - t_req)).argmin()
                t_found = sorted_available_times[idx_closest]
                # Check tolerance (e.g., if requested time is too far from any saved step)
                if abs(t_found - t_req) > 1e-5:
                    # Skip if we don't have this time step
                    continue
                dataset_path = time_to_dataset[t_found]
                # LOAD DATA
                if dataset_path in f:
                    data = f[dataset_path][:]
                    # Inject into Function
                    # Safety check on size
                    if data.size != p_num.vector().local_size():
                        print(f"Warning: Size mismatch at t={t_req}. Skipping.")
                        continue
                    p_num.vector().set_local(data)
                    p_num.vector().apply("insert")
                    # Compute Error
                    terzaghi_expr.t = t_req
                    p_theo.interpolate(terzaghi_expr)
                    error_L2 = dolfin.errornorm(p_theo, p_num, 'L2')
                    l2_errors.append(error_L2)
                    times_plotted.append(t_req)
                else:
                    print(f"Warning: Path {dataset_path} not found in HDF5.")
    except Exception as e:
        print(f"Error reading HDF5: {e}")
        return
    if l2_errors:
        print("Successfully computed L2 errors")
    else:
        print("No errors computed.")
    return l2_errors, times_plotted

def compute_L2_error_test(V_p, t, L, load_magnitude, cv , t_init, kmax, xdmf_stem_name, pl_func_name):
    """
    Computes L2 error norms comparing numerical results to Terzaghi analytical solution.
    Modified to be MPI-safe using dolfin.XDMFFile.read_checkpoint.
    """
    xdmf_path = xdmf_stem_name + ".xdmf"
    
    if not os.path.exists(xdmf_path):
        if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
            print(f"CRITICAL: Files not found ({xdmf_stem_name}).")
        return [], []

    # 1. Parse XML map to associate Time -> Index (Counter)
    # We need the index because read_checkpoint usually takes a counter integer.
    # All ranks can parse this lightweight XML safely.
    tree = ET.parse(xdmf_path)
    root = tree.getroot()
    
    # Store found times: set of available time steps
    available_times = []
    
    for grid in root.findall(".//Grid"):
        time_node = grid.find("Time")
        if time_node is None:
            continue
        t_val = float(time_node.get("Value"))
        
        # Verify this grid contains our target attribute
        has_attr = False
        for attr in grid.findall("Attribute"):
            if attr.get("Name") == pl_func_name:
                has_attr = True
                break
        
        if has_attr:
            available_times.append(t_val)
            
    # Sort times to determine the implicit counter index (0, 1, 2...)
    available_times = numpy.sort(numpy.array(list(set(available_times))))
    
    if len(available_times) == 0:
        if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
            print(f"CRITICAL: Variable '{pl_func_name}' not found in XDMF.")
        return [], []

    # 2. Setup FEniCS Functions
    p_theo = dolfin.Function(V_p, name="Analytical Pressure")
    p_num  = dolfin.Function(V_p, name="Numerical Pressure")
    
    terzaghi_expr = terzaghi_analytics.TerzaghiExpression(
        p0=load_magnitude, L=L, cv=cv, t=0.0, tstart=t_init, kmax=kmax, degree=2
    )
    
    l2_errors = []
    times_plotted = []
    
    comm = dolfin.MPI.comm_world

    # 3. Read Data using XDMFFile (MPI Safe)
    # We rely on the sorted order of available_times to infer the checkpoint index.
    # Note: FEniCS XDMFFile.read_checkpoint() uses an integer counter. 
    # This assumes the file was written sequentially.
    
    with dolfin.XDMFFile(comm, xdmf_path) as xdmf_file:
        for t_req in t:
            # Find closest available time step
            idx_closest = (numpy.abs(available_times - t_req)).argmin()
            t_found = available_times[idx_closest]
            
            # Check tolerance
            if abs(t_found - t_req) > 1e-4:
                continue
                
            # The 'counter' is the index in the sorted list of times
            # (Assuming standard time series writing)
            counter = int(idx_closest)

            try:
                # MPI-safe read: distributes global data to local process
                xdmf_file.read_checkpoint(p_num, pl_func_name, counter)
                
                # Update analytical solution
                terzaghi_expr.t = t_req
                p_theo.interpolate(terzaghi_expr)
                
                # Compute Error (MPI-safe: errornorm performs global reduction)
                error_L2 = dolfin.errornorm(p_theo, p_num, 'L2')
                
                l2_errors.append(error_L2)
                times_plotted.append(t_req)
                
            except Exception as e:
                if dolfin.MPI.rank(comm) == 0:
                    print(f"Error reading checkpoint at t={t_req} (idx={counter}): {e}")
                continue

    return l2_errors, times_plotted