r"""Map figures: quick-look maps and the sampled stations."""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def plot_maps(
    lat,
    lon,
    values,
    output_name,
    bathy_nc_path=None,
    bathy_var_name="bathymetry",
    zoom_in=(26.5, 32.0, 41.95, 47.0),
    bathy_contours=(25, 50, 100, 150),
    cmap="viridis",
    vmin=None,
    vmax=None,
    show_coastline=True,
    coastline_level=0.0,
    coastline_color="black",
    coastline_linewidth=1.0,
    show=False,
):
    """Plot full and zoomed maps for a single variable using lat/lon and values vectors.

    If bathymetry contains NaNs, coastline is drawn from the NaN boundary (sea/land mask).
    Otherwise, coastline is drawn from the bathymetry contour at coastline_level.
    """
    lat = np.asarray(lat).ravel()
    lon = np.asarray(lon).ravel()
    values = np.asarray(values).ravel()

    if not (len(lat) == len(lon) == len(values)):
        raise ValueError(
            f"lat, lon, and values must have equal length. "
            f"Got {len(lat)}, {len(lon)}, {len(values)}"
        )


    bathy_ds = None
    bathy_lon = None
    bathy_lat = None
    bathy_values = None
    bathy_has_nan = False

    if bathy_nc_path is not None:
        bathy_ds = xr.open_dataset(bathy_nc_path)
        if bathy_var_name not in bathy_ds:
            raise ValueError(f"Variable '{bathy_var_name}' not found in {bathy_nc_path}")
        if "lat" not in bathy_ds or "lon" not in bathy_ds:
            raise ValueError("Bathymetry dataset must contain 'lat' and 'lon' variables.")

        bathy_lon = bathy_ds["lon"].values
        bathy_lat = bathy_ds["lat"].values
        bathy_values = np.asarray(bathy_ds[bathy_var_name].values)

        finite_count = int(np.isfinite(bathy_values).sum())
        if finite_count == 0:
            raise ValueError(
                f"Bathymetry '{bathy_var_name}' contains only NaNs in {bathy_nc_path}."
            )

        bathy_has_nan = bool(np.isnan(bathy_values).any())

    valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(values)

    # Zoomed map (NW shelf)
    zoom_mask = (
        valid
        & (lon >= zoom_in[0])
        & (lon <= zoom_in[1])
        & (lat >= zoom_in[2])
        & (lat <= zoom_in[3])
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    sc = ax.scatter(
        lon[zoom_mask],
        lat[zoom_mask],
        c=values[zoom_mask],
        cmap=cmap,
        s=40,
        edgecolors="none",
        vmin=vmin,
        vmax=vmax,
    )

    if bathy_ds is not None:
        ax.contour(
            bathy_lon,
            bathy_lat,
            bathy_values,
            levels=bathy_contours,
            colors="#FFFFFF",
            linewidths=0.8,
        )

        if show_coastline:
            if bathy_has_nan:
                sea_mask = np.isfinite(bathy_values).astype(float)
                ax.contour(
                    bathy_lon,
                    bathy_lat,
                    sea_mask,
                    levels=[0.5],
                    colors=coastline_color,
                    linewidths=coastline_linewidth,
                )
            else:
                ax.contour(
                    bathy_lon,
                    bathy_lat,
                    bathy_values,
                    levels=[coastline_level],
                    colors=coastline_color,
                    linewidths=coastline_linewidth,
                )

    ax.set_xlim(zoom_in[0], zoom_in[1])
    ax.set_ylim(zoom_in[2], zoom_in[3])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"zoom_{output_name}")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(output_name)
    ax.grid(False)

    if show:
        plt.show()
    if bathy_ds is not None:
        bathy_ds.close()
    return fig



def plot_stations(ax, coords: np.ndarray, size: float = 10, label: str = "stations"):
    r"""Mark the sampled stations on a map axis, as small white dots with a black edge.

    coords: (n, 2+) array of lat, lon (station_coordinates.pt); stations sharing a position are drawn once.
    """
    coords = np.unique(np.asarray(coords)[:, :2], axis=0)
    ax.scatter(coords[:, 1], coords[:, 0], s=size, c="white", edgecolors="black", linewidths=0.5, zorder=10, label=label)
    return ax
