import cdflib
import numpy as np
import pandas as pd


def read_cdf_files_to_dataframe(cdf_file_list, variables_to_read):
    frames = []
    for path in cdf_file_list:
        cdf = cdflib.CDF(path)
        columns = {}
        for var in variables_to_read:
            values = np.asarray(cdf.varget(var))
            # vector variables become one array per row
            columns[var] = list(values) if values.ndim > 1 else values
        frames.append(pd.DataFrame(columns))  # fails if lengths differ

    if not frames:
        return pd.DataFrame(columns=variables_to_read)
    return pd.concat(frames, ignore_index=True)
