#------------------------------------#
# Author:        Thomas Lavigne      #
# Affiliation:   LMS, Polytechnique  #
# Fund:          ANR ROSALY          #
# Date:          18-12-2025          #
#------------------------------------#
#
def transpose_csv(input_file,output_file):
    import csv
    with open(input_file, newline='') as f:
        reader = csv.reader(f)
        rows = list(reader)

    # Séparer le header et les données
    header = rows[0]       # première ligne
    data = rows[1:]        # toutes les autres lignes

    # Transposer seulement les données
    transposed_data = list(map(list, zip(*data)))

    # Réécrire le CSV avec le header inchangé
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)           # écrire le header original
        writer.writerows(transposed_data) # écrire les données transposées
    print(f"Transposition terminée pour latex: {output_file}")

def export_to_csv(data, filename, header=None):
    """
    Exports data to a CSV file with an optional header.

    Parameters:
    ----------
    data : list of lists
        The data to be written to the CSV file. Each inner list represents a row.

    filename : str
        The name of the CSV file to which the data will be written. This file will
        be created if it doesn't exist, or overwritten if it does.

    header : list, optional
        A list representing the header row. If provided, this will be written at the
        top of the CSV file before any data rows.

    Exceptions:
    -----------
    If an error occurs during file writing, an error message will be printed
    with details of the exception.

    Notes:
    ------
    - The file is written in write mode ('w'), so any existing file with the same
    name will be overwritten.
    - The 'newline' parameter is set to an empty string to avoid extra blank lines
    between rows on Windows systems.
    """
    import csv
    try:
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            if header:
                writer.writerow(header)
            writer.writerows(data)
            print(f"Data exported to {filename} successfully")
    except Exception as e:
        print(f"An error occurred while exporting data to {filename}: {e}")