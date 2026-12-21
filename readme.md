# Core files (DRaD/)

-config.py: folder locations, default settings and logging. The DRAD_ROOT environment variable moves all data folders elsewhere.
-pipeline.py: the main loop. For each month it downloads, processes, saves, makes coarser time steps, plots and cleans up, and one failed month doesn't stop the others.
-cdfutil.py: helpers for CDF data files, such as converting timestamps, splitting vector columns and blanking "no data" values.
-coords.py: fetches each spacecraft's distance, latitude and longitude, then interpolates them onto the data's timestamps.
-resample.py: averages measurements into time bins, and carries slow instruments' values across finer time steps.
-physics.py: derived quantities such as pressures, Alfvén speed, entropy and magnetic polarity.
-filters.py: optional limits applied when loading data, so the saved files stay unchanged.
-storage.py: names, writes and reads the Parquet files, including their descriptive metadata.
-read_cdf_to_df.py: reads CDF files into tables.
-filefinder.py: finds the raw files for a date range.
-get_coordinates.py: gets spacecraft positions and calculates Carrington longitude.
-utils.py: draws the time series plots.

# Spacecraft files (DRaD/spacecraft/)

-__init__.py: looks up a spacecraft by its name.
-base.py: everything the spacecraft share, including reducing, loading, filtering and deleting raw files.
-psp.py: Parker Solar Probe's magnetic field, ion and density instruments, including which density source to use.
-solo.py: Solar Orbiter's magnetic field, particle and composition data.
-stereo_a.py: STEREO-A's magnetic field and proton data.
-omni.py: near-Earth OMNI data, with field and velocity converted to the same coordinate frame (RTN) as the others.
-maven.py: MAVEN data at Mars, with a filter that keeps only solar wind periods.

# Tests

-test_physics.py: checks the formulas against expected values.
-test_resample.py: checks time binning and coordinate interpolation.
-test_pipeline.py: runs the whole process with a fake spacecraft, without network access. As noted earlier, some of -these tests fail as shipped.

