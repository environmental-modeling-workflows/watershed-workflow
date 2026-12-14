"""Functions for manipulating soil properties.

Computes soil properties such as permeability, porosity, and van Genutchen
parameters given texture properties using the Rosetta model.

Also provides functions for gap filling soil data via clustering,
dataframe manipulations to merge soil type regions with shared values,
etc.

"""
from typing import Tuple, List, Optional

import importlib
import inspect
import numpy as np
import logging
import pandas as pd
import geopandas as gpd
import xarray as xr
import rosetta

# rosetta's package __init__ re-exports the rosetta() function under the
# same name as the `rosetta.rosetta` submodule, shadowing it -- so
# `rosetta.rosetta.SoilDatum` does not resolve.  Reach the submodule
# directly to get at SoilDatum, which (unlike SoilData.from_array) has
# been stable across rosetta-soil 0.1.x through 0.3.x.
_rosetta_impl = importlib.import_module('rosetta.rosetta')

# rosetta-soil <0.3 always returned columns 2-4 (alpha, n, Ksat) as
# log10 values and had no `estimate_type` kwarg.  rosetta-soil >=0.3
# added `estimate_type`, defaulting to 'arith' -- which returns those
# same columns in LINEAR space (the arithmetic mean of the bootstrap
# ensemble, not the mean in log space), silently changing the meaning
# of the output.  All downstream unit conversion in this module
# assumes log-space alpha/n/Ksat, so we must explicitly request
# `estimate_type='log'` on versions that support it; older versions
# reject the kwarg entirely and are log-space unconditionally.
_ROSETTA_ACCEPTS_ESTIMATE_TYPE = \
    'estimate_type' in inspect.signature(_rosetta_impl.rosetta).parameters

import watershed_workflow.utils.config
import watershed_workflow.sources.standard_names as names

__all__ = [
    'computeVanGenuchtenModel_Rosetta',
    'computeVanGenuchtenModelFromSSURGO',
    'computeVanGenuchtenModelFromRasters',
    'convertRosettaToATS',
    'cluster',
    'computeVGAlphaFromPermeability',
    'computeVanGenuchtenSmoothing',
    'getDefaultBedrockProperties',
    'mangleGLHYMPSProperties',
    'dropDuplicates',
]


# Column names Rosetta accepts, in the positional order its SoilDatum
# namedtuple requires.  th33 (field capacity) and th1500 (wilting point)
# are optional refinements to the model; sand/silt/clay are always
# required, and bulk density is required to get Ksat.
_ROSETTA_INPUT_COLUMNS = ['sand pct [%]', 'silt pct [%]', 'clay pct [%]',
                          'bulk density [g/cm^3]', 'field capacity [cm^3 cm^-3]',
                          'wilting point [cm^3 cm^-3]']


def computeVanGenuchtenModel_Rosetta(data: pd.DataFrame) -> pd.DataFrame:
    """Return van Genuchten model parameters using the Rosetta v3 model.

    (Zhang and Schaap, 2017 WRR)

    Parameters
    ----------
    data : pd.DataFrame
      One row per sample.  Must include columns 'sand pct [%]', 'silt
      pct [%]', and 'clay pct [%]'; may optionally include 'bulk
      density [g/cm^3]', 'field capacity [cm^3 cm^-3]', and 'wilting
      point [cm^3 cm^-3]' to further constrain the model (Rosetta uses
      progressively more accurate sub-models as more of these are
      provided).  Missing optional columns, or NaN entries within
      them, are treated as unknown for that sample.  The row order of
      the input is preserved in the output.

    Returns
    -------
    pd.DataFrame
      van Genuchten model parameters, one row per input row, in the
      same order as ``data``.

    """
    missing_required = [c for c in _ROSETTA_INPUT_COLUMNS[:3] if c not in data.columns]
    if missing_required:
        raise ValueError(f'computeVanGenuchtenModel_Rosetta: data is missing required '
                          f'column(s) {missing_required}')

    logging.info(f'Running Rosetta for van Genutchen parameters')

    # Build one SoilDatum per row, in Rosetta's expected column order.
    # Columns not provided are treated as entirely missing (None for
    # every row) rather than as a required, all-NaN column.
    aligned = pd.DataFrame({ col: data[col] if col in data.columns else np.nan
                             for col in _ROSETTA_INPUT_COLUMNS })
    soildata = rosetta.SoilData([
        _rosetta_impl.SoilDatum(*row) for row in aligned.itertuples(index=False, name=None)
    ])
    if _ROSETTA_ACCEPTS_ESTIMATE_TYPE:
        result_mean, result_std, codes = rosetta.rosetta(3, soildata, estimate_type='log')
    else:
        result_mean, result_std, codes = rosetta.rosetta(3, soildata)
    logging.info(f'  ... done')
    result_mean = np.array(result_mean)

    # check results
    #   output log10 of VG-alpha,VG-n, and Ks
    df = pd.DataFrame(columns=[
        'Rosetta residual volumetric water content [cm^3 cm^-3]',
        'Rosetta saturated volumetric water content [cm^3 cm^-3]',
        'Rosetta log van Genuchten alpha [cm^-1]', 'Rosetta log van Genuchten n [-]',
        'Rosetta log Ksat [um s^-1]'
    ],
                      dtype=float)
    df['Rosetta residual volumetric water content [cm^3 cm^-3]'] = result_mean[:, 0]
    df['Rosetta saturated volumetric water content [cm^3 cm^-3]'] = result_mean[:, 1]
    df['Rosetta log van Genuchten alpha [cm^-1]'] = result_mean[:, 2]
    df['Rosetta log van Genuchten n [-]'] = result_mean[:, 3]
    df['Rosetta log Ksat [um s^-1]'] = np.log10(
        (10**result_mean[:, 4]) / 86400 * 1e4)  # log cm/d --> log um/s
    return df


def computeVanGenuchtenModelFromSSURGO(df: pd.DataFrame) -> pd.DataFrame:
    """Get van Genutchen model parameters using Rosetta v3.
    
    Parameters
    ----------
    df : pd.DataFrame
      SSURGO properties dataframe, from manager_nrcs.FileManagerNRCS().get_properties()
    
    Returns
    -------
    pd.DataFrame
      df with new properties defining the van Genuchten model.  Note
      that this may be smaller than df as entries in df that have NaN
      values in soil composition (and therefore cannot calculate a
      VGM) will be dropped.

    """
    ssurgo_to_rosetta = {
        'total sand pct [%]': 'sand pct [%]',
        'total silt pct [%]': 'silt pct [%]',
        'total clay pct [%]': 'clay pct [%]',
        'bulk density [g/cm^3]': 'bulk density [g/cm^3]',
    }
    df_rosetta = df.dropna(subset=list(ssurgo_to_rosetta.keys()))
    data = df_rosetta[list(ssurgo_to_rosetta.keys())].rename(columns=ssurgo_to_rosetta)
    vgm = computeVanGenuchtenModel_Rosetta(data)

    n_shapes = len(df_rosetta)
    n_resp = len(vgm["Rosetta residual volumetric water content [cm^3 cm^-3]"])
    logging.info(f'  requested {n_shapes} values')
    logging.info(f'  got {n_resp} responses')
    assert (n_shapes == n_resp)

    vgm['mukey'] = df_rosetta['mukey'].values

    # merge back so that we do not lose data
    assert ('mukey' in df.keys())
    assert ('mukey' in df_rosetta.keys())
    assert ('mukey' in vgm.keys())
    merged = pd.merge(vgm, df, how='outer', left_on='mukey', right_on='mukey')
    assert (len(merged) == len(df))
    return merged


def computeVanGenuchtenModelFromRasters(ds: xr.Dataset) -> xr.Dataset:
    """Apply Rosetta pixel-by-pixel to gridded sand/silt/clay/bdod and add VG parameters.

    Expects ``ds`` to contain variables ``sand`` (%), ``silt`` (%), ``clay`` (%), and
    ``bdod`` (kg/dm³, equivalent to g/cm³) with dimensions ``(depth, y, x)``.  Runs
    Rosetta v3 on every pixel at every depth layer and appends the resulting van
    Genuchten parameters as new variables in the same dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with ``sand``, ``silt``, ``clay``, ``bdod`` variables, each shaped
        ``(depth, y, x)``.

    Returns
    -------
    xr.Dataset
        Input dataset with five new variables added, each shaped ``(depth, y, x)``:

        - ``residual saturation [-]``
        - ``porosity [-]``
        - ``van Genuchten alpha [Pa^-1]``
        - ``van Genuchten n [-]``
        - ``permeability [m^2]``

    Notes
    -----
    Pixels where any of the four input variables is NaN are passed to Rosetta as NaN
    and Rosetta propagates NaN to all output columns, which are preserved in the
    output arrays.
    """
    required = ['sand', 'silt', 'clay', 'bdod']
    for v in required:
        if v not in ds:
            raise ValueError(f"computeVanGenuchtenModelFromRasters: dataset missing variable '{v}'")

    # Reference shape from sand; all four must share the same dims.
    ref = ds['sand']
    shape = ref.shape   # (depth, y, x)
    dims = ref.dims
    coords = ref.coords

    # Flatten to (npixels,) per variable across all depths at once, and
    # label columns to match computeVanGenuchtenModel_Rosetta's expected input.
    data = pd.DataFrame({
        'sand pct [%]': ds['sand'].values.ravel(),
        'silt pct [%]': ds['silt'].values.ravel(),
        'clay pct [%]': ds['clay'].values.ravel(),
        'bulk density [g/cm^3]': ds['bdod'].values.ravel(),   # kg/dm³ == g/cm³ — correct units for Rosetta
    })
    rosetta_df = computeVanGenuchtenModel_Rosetta(data)

    # Convert Rosetta log-space outputs to ATS units, working directly on the
    # flat arrays to avoid the DataFrame overhead of convertRosettaToATS.
    theta_r = rosetta_df['Rosetta residual volumetric water content [cm^3 cm^-3]'].values
    theta_s = rosetta_df['Rosetta saturated volumetric water content [cm^3 cm^-3]'].values
    log_alpha = rosetta_df['Rosetta log van Genuchten alpha [cm^-1]'].values
    log_n     = rosetta_df['Rosetta log van Genuchten n [-]'].values
    log_ksat  = rosetta_df['Rosetta log Ksat [um s^-1]'].values

    sres  = theta_r / theta_s                      # residual saturation [-]
    poro  = theta_s                                # porosity == sat. vol. water content [-]
    alpha = 10**log_alpha * 100 / 1000 / 10        # cm^-1 → Pa^-1
    n     = 10**log_n                              # [-]
    perm  = 10**log_ksat * 1.e-13                  # um/s → m^2

    def _make_da(flat_arr, name, units):
        return xr.DataArray(
            flat_arr.reshape(shape).astype(np.float32),
            dims=dims,
            coords=coords,
            attrs={'long_name': name, 'units': units},
        )

    ds = ds.assign({
        'residual saturation [-]':      _make_da(sres,  'Residual saturation',          '-'),
        'porosity [-]':                 _make_da(poro,  'Porosity',                     '-'),
        'van Genuchten alpha [Pa^-1]':  _make_da(alpha, 'van Genuchten alpha',           'Pa^-1'),
        'van Genuchten n [-]':          _make_da(n,     'van Genuchten n',               '-'),
        'permeability [m^2]':           _make_da(perm,  'Saturated hydraulic conductivity as permeability', 'm^2'),
    })
    return ds


def convertRosettaToATS(df: pd.DataFrame) -> pd.DataFrame:
    """Converts units from aggregated, Rosetta standard-parameters to ATS.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Rosetta parameters to convert.

    Returns
    -------
    pd.DataFrame
        DataFrame with parameters converted to ATS units and naming conventions.

    """
    df_new = pd.DataFrame()
    for k in df.keys():
        if k == 'Rosetta log Ksat [um s^-1]':
            knew = 'Rosetta permeability [m^2]'
            vals = 10**df[k] * 1.e-13
            df_new[knew] = vals
        elif k == 'Rosetta log van Genuchten n [-]':
            knew = 'van Genuchten n [-]'
            vals = 10**df[k]
            df_new[knew] = vals
        elif k == 'Rosetta log van Genuchten alpha [cm^-1]':
            knew = 'van Genuchten alpha [Pa^-1]'
            vals = 10**df[k] * 100 / 1000 / 10
            df_new[knew] = vals
        elif k == 'Rosetta residual volumetric water content [cm^3 cm^-3]':
            knew = 'residual saturation [-]'
            vals = df[k] / df['Rosetta saturated volumetric water content [cm^3 cm^-3]']
            df_new[knew] = vals
        elif k == 'Rosetta saturated volumetric water content [cm^3 cm^-3]':
            knew = 'Rosetta porosity [-]'
            df_new[knew] = df[k]
        elif k == 'log Ksat [um s^-1]':
            knew = 'permeability [m^2]'
            vals = 10**df[k] * 1.e-13
            df_new[knew] = vals
        else:
            df_new[k] = df[k]
    return df_new


def _whiten(observations: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Returns whitened observations and statistics for use in unwhiten.

    Parameters
    ----------
    observations : np.ndarray
        Input observations to whiten.

    Returns
    -------
    whitened : np.ndarray
        Whitened observations (zero mean, unit variance).
    stats : tuple of np.ndarray
        Tuple containing (means, standard_deviations) for unwhitening.

    """
    means = np.mean(observations, axis=0)
    whitened = observations - np.expand_dims(means, 0)
    std = np.std(whitened, axis=0)
    std[std == 0] = 1
    whitened = whitened / np.expand_dims(std, 0)
    return whitened, (means, std)


def _unwhiten(observations: np.ndarray, dat: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Applies the inverse of whitening transformation.

    Parameters
    ----------
    observations : np.ndarray
        Whitened observations to transform back.
    dat : tuple of np.ndarray
        Statistics from _whiten: (means, standard_deviations).

    Returns
    -------
    np.ndarray
        Un-whitened observations with original scale and offset.

    """
    means, std = dat
    return observations * np.expand_dims(std, 0) + np.expand_dims(means, 0)


def cluster(rasters: np.ndarray,
            nbins: int) -> Tuple[np.ndarray, np.ndarray, Tuple[float, np.ndarray]]:
    """Given a bunch of raster bands, cluster into nbins.

    Returns the coloring map of the clusters.  This is used to fill in
    missing soil property data.

    Parameters
    ----------
    rasters : np.ndarray((nx,ny,nbands))
      nbands rasters providing spatial information on which to be clustered.
    nbins : int
      Number of bins to cluster into.

    Returns
    -------
    codebook : np.ndarray((nbins,nbands))
      The nbins centroids of the clusters.
    codes : np.ndarray((nx, ny), int)
      Which cluster each point belongs to.
    distortion : (float, np.ndarray((nx*ny))
      The distortion of the kmeans, and the distance between the
      observation and its nearest code.

    """
    import scipy.cluster.vq
    if len(rasters.shape) == 2:
        rasters = np.expand_dims(rasters, -1)
    assert (len(rasters.shape) == 3)
    in_shp = rasters.shape[0:2]
    total_shp = in_shp[0] * in_shp[1]

    obs = np.reshape(rasters, (-1, rasters.shape[-1]))
    obs_nonan = obs[~np.isnan(obs[:, 0]), :]

    whiten_obs, whiten_dat = _whiten(obs_nonan)
    codebook, dist1 = scipy.cluster.vq.kmeans(whiten_obs, nbins)
    code, dist2 = scipy.cluster.vq.vq(whiten_obs, codebook)
    codebook = _unwhiten(codebook, whiten_dat)

    codes_nan = -1 * np.ones((total_shp, ), 'i')
    codes_nan[~np.isnan(obs[:, 0])] = code
    return codebook, codes_nan.reshape(in_shp), (dist1, dist2)


def computeVGAlphaFromPermeability(perm: np.ndarray, poro: np.ndarray) -> np.ndarray:
    """Compute van Genuchten alpha from permeability and porosity.

    Uses the relationship from Guarracino WRR 2007.

    Parameters
    ----------
    perm : array(double)
      Permeability, in [m^2]
    poro : array(double)
      Porosity, [-]

    Returns
    -------
    alpha : array(double)
      van Genuchten alpha, in [Pa^-1]

    """
    # note all constants are as used in Guarracino paper to not
    # introduce biases in unit changes.
    K_m_per_s = perm * 998. * 9.8 / 1e-3
    K_cm_per_d = K_m_per_s * 100 * 86400.
    alpha_per_cm = np.sqrt(K_cm_per_d / 4.65e4 / poro)
    alpha_per_Pa = alpha_per_cm * 100 / 998. / 9.8
    return alpha_per_Pa


def computeVanGenuchtenSmoothing(df: pd.DataFrame,
                                 kr_smoothing_width: float = 0.01,
                                 saturation_smoothing_alpha_pc: float = 0.1) -> pd.DataFrame:
    """Add ATS smoothing parameters for van Genuchten-Mualem curves near saturation.

    ATS's van Genuchten WRM can replace the curves near saturation with cubic
    splines.  This sets those parameters to well-behaved defaults:

    * ``smoothing interval width [saturation]`` -- relative permeability is
      splined over saturation in [1 - width, 1], for every soil.
    * ``saturation smoothing interval [Pa]`` -- saturation is splined over
      capillary pressure in [0, saturation_smoothing_alpha_pc / alpha], for
      soils with n < 2, and 0 (no smoothing) otherwise.

    Notes
    -----
    With m = 1 - 1/n, Se the effective saturation, and pc the capillary
    pressure, near saturation (pc -> 0, eps = 1 - Se):

    * Se(pc) ~ 1 - m (alpha pc)^n, so dS/dpc ~ pc^(n-1) -> 0 for all n > 1,
      but d2S/dpc2 ~ pc^(n-2) is infinite for n < 2.
    * kr(Se) ~ 1 - 2 (eps/m)^m, so dkr/dS ~ eps^(m-1) is infinite at S = 1
      for every n, since m < 1.
    * ATS's primary variable is pressure, so the Jacobian needs
      dkr/dpc = dkr/dS * dS/dpc ~ pc^(-1) * pc^(n-1) = pc^(n-2).  This is
      infinite for n < 2, has a kink at n = 2, and is smooth for n > 2.  This
      is the threshold between "good" and "bad" van Genuchten parameters.

    Relative permeability is smoothed for all n, not just n < 2: ATS
    evaluates dkr/dS and dS/dpc separately and multiplies them, so near
    saturation it multiplies a huge number by a tiny one even when n > 2, and
    returns dkr/dS = 0 once it is within round-off of saturation.  Smoothing
    in saturation removes the singular factor.  For large n this barely
    changes kr (by about 0.03 at n = 3 with a 1% width).

    A width of 1% in saturation corresponds to alpha * pc of about 0.1 for
    1.2 < n < 1.6, the range where the singularity is strongest, so a
    constant width in saturation is nearly equivalent to a constant width in
    scaled pressure there.  For small n the spline replaces vG-Mualem's
    near-vertical drop in kr just below saturation with a shoulder of width
    about 0.1 / alpha, acting much like an air-entry pressure.

    Saturation itself is only non-smooth (infinite second derivative) for
    n < 2, which makes the storage Jacobian non-Lipschitz at the water table
    and degrades Newton convergence there.  The smoothing interval is a
    pressure, so it scales with 1 / alpha, using the same scaled width as the
    relative permeability smoothing.

    Parameters
    ----------
    df : pd.DataFrame
      Soil properties, with columns ``van Genuchten alpha [Pa^-1]`` and
      ``van Genuchten n [-]``.
    kr_smoothing_width : float, optional
      Width of the relative permeability smoothing interval, in saturation.
    saturation_smoothing_alpha_pc : float, optional
      Width of the saturation smoothing interval, in units of 1 / alpha.

    Returns
    -------
    pd.DataFrame
      Copy of df with columns ``smoothing interval width [saturation]`` and
      ``saturation smoothing interval [Pa]`` added.

    """
    df = df.copy()
    alpha = df['van Genuchten alpha [Pa^-1]']
    n = df['van Genuchten n [-]']
    df['smoothing interval width [saturation]'] = kr_smoothing_width
    df['saturation smoothing interval [Pa]'] = np.where(n < 2.0,
                                                        saturation_smoothing_alpha_pc / alpha,
                                                        0.0)
    return df


# make a bedrock dataframe
def getDefaultBedrockProperties() -> pd.DataFrame:
    """Simple helper function to get a one-row dataframe with bedrock properties.

    Returns
    -------
    pd.DataFrame
      Sane default bedrock soil properties.

    """
    poro = 0.05
    perm = 1.0e-16

    df = pd.DataFrame()
    df['ats_id'] = [999, ]
    df[names.ID] = [999, ]
    df[names.NAME] = ['bedrock', ]
    df['porosity [-]'] = [poro, ]
    df['permeability [m^2]'] = [perm, ]
    df['van Genuchten alpha [Pa^-1]'] = computeVGAlphaFromPermeability(np.array([perm,]),
                                                                       np.array([poro,]))
    df['van Genuchten n [-]'] = 1.5
    df['residual saturation [-]'] = 0.01
    df['source'] = 'n/a'
    df.set_index('ats_id', drop=True, inplace=True)
    return df


def mangleGLHYMPSProperties(shapes: gpd.GeoDataFrame,
                            min_porosity: float = 0.01,
                            max_permeability: float = np.inf,
                            max_vg_alpha: float = np.inf,
                            residual_saturation: float = 0.01,
                            van_genuchten_n: float = 1.5) -> gpd.GeoDataFrame:
    """GLHYMPs properties need their units changed and variables renamed.

    Parameters
    ----------
    shapes : gpd.GeoDataFrame
    min_porosity : float, optional
      Some GLHYMPS entries have 0 porosity; this sets a floor on that
      value.  Default is 0.01.
    max_permeability : float, optional
      If provided, sets a ceiling on the permeability.
    max_vg_alpha : float, optional
      If provided, sets a ceiling on the vG alpha.

    Returns
    -------
    pd.DataFrame
      The resulting properties in standard form, names, and units.
    """
    assert (len(shapes) > 0)

    ids = shapes['OBJECTID_1']
    shapes[names.ID] = shapes['OBJECTID_1']

    Ksat = shapes['logK_Ferr_'].to_numpy(dtype=float)
    Ksat = 10**(Ksat / 100)  # units = m^2, division by 100 is per GLHYMPS Readme file
    Ksat = np.minimum(Ksat, max_permeability)
    Ksat_std = shapes['K_stdev_x1'].to_numpy(dtype=float)
    Ksat_std = Ksat_std / 100  # division by 100 is per GLHYMPS readme
    poro = shapes['Porosity_x'].to_numpy(dtype=float) / 100.0 # division by 100 is per GLHYMPS readme

    # GLHYMPs punts on Alluvial & Colluvial sediments, setting their
    # porosity to 0? Here we set it to 0.4, which is a bit arbitrary,
    # but in the reasonable range for silty alluvial sediments.
    all_coll = shapes['XX'].isin(['Au', 'Cu'])
    poro = np.where(np.bitwise_and(poro == 0.0, all_coll),
                    0.4, poro)

    # set a floor on non-zero porosity
    poro = np.where(np.bitwise_and(poro < min_porosity, poro > 0.0),
                    min_porosity, poro)

    # finally, set 0 to nan
    poro = np.where(poro == 0.0, np.nan, poro)

    # derived properties
    # - this scaling law has trouble for really small porosity,
    # - especially high permeability low porosity
    vg_alpha = np.minimum(computeVGAlphaFromPermeability(Ksat, poro), max_vg_alpha)

    properties = gpd.GeoDataFrame(data={
        names.ID: ids,
        names.NAME: [f'GLHYMPS-{id}' for id in ids],
        'source': 'GLHYMPS',
        'permeability [m^2]': Ksat,
        'logk_stdev [-]': Ksat_std,
        'porosity [-]': poro,
        'van Genuchten alpha [Pa^-1]': vg_alpha,
        'van Genuchten n [-]': van_genuchten_n,
        'residual saturation [-]': residual_saturation,
        'description': shapes['Descriptio'],
        'type': shapes['XX']
    },
                                  geometry=shapes.geometry,
                                  crs=shapes.crs)
    return properties


def dropDuplicates(df: pd.DataFrame,
                   varying_columns: List[str]) -> pd.DataFrame:
    """Removes duplicate rows by merging rows with identical values in all columns except those specified.
    
    Rows are considered duplicates if they have identical values in all columns
    except those listed in varying_columns. For duplicate rows, the varying columns
    are aggregated into tuples containing all values from the merged rows.
    
    For GeoDataFrames, the geometry column is automatically unioned using unary_union
    and cannot be included in varying_columns.
    
    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        The input DataFrame to process.
    varying_columns : list of str
        Column names that are allowed to vary within duplicate groups. Values
        from these columns will be collected into tuples. Cannot include the
        geometry column for GeoDataFrames.
    
    Returns
    -------
    pd.DataFrame or gpd.GeoDataFrame
        A new DataFrame with duplicate rows merged. Returns the same type as
        the input (GeoDataFrame preserves CRS if applicable).
    
    Raises
    ------
    ValueError
        If varying_columns includes the geometry column for a GeoDataFrame.
    """
    # Check if it's a GeoDataFrame
    is_geo = hasattr(df, 'geometry') and df.geometry is not None
    
    if is_geo:
        geom_col = df.geometry.name
        # Geometry column cannot be in varying_columns for GeoDataFrame
        if geom_col in varying_columns:
            raise ValueError(f"Geometry column '{geom_col}' cannot be in varying_columns for GeoDataFrame")
    
    # Columns that must be identical for rows to be merged
    grouping_cols = [col for col in df.columns if col not in varying_columns]
    
    # Remove geometry from grouping cols if it's a GeoDataFrame
    if is_geo and geom_col in grouping_cols:
        grouping_cols.remove(geom_col)
    
    # Group by the identical columns
    grouped = df.groupby(grouping_cols, dropna=False, sort=False)
    
    # Build aggregation dictionary
    agg_dict = {}
    
    # Collect varying columns, creating a new string version
    for col in varying_columns:
        agg_dict[col] = lambda x: '_'.join([str(y) for y in x])
    
    # Union geometries if GeoDataFrame
    if is_geo:
        from shapely.ops import unary_union
        agg_dict[geom_col] = lambda x: unary_union(x.tolist())
    
    # Apply aggregation and reset index
    result = grouped.agg(agg_dict).reset_index()
    
    # Preserve GeoDataFrame type
    if is_geo:
        from geopandas import GeoDataFrame
        result = GeoDataFrame(result, geometry=geom_col, crs=df.crs)
    
    return result

