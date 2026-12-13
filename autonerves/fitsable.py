from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    try:
        from astropy.io import fits
    except ImportError:
        pass

import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union, List


# Exactly 8 characters, and that ceiling is load-bearing rather than stylistic.
# A 9-character keyword does not raise here: astropy silently promotes it to a
# HIERARCH card, which `header.get("...")` by the short name then misses,
# returning None. The reader in ``autoarray.util.dataset_util`` treats None as
# "unknown regime" and falls back to its shape heuristic -- so an over-long key
# would not fail loudly, it would quietly un-fix the interferometer case this
# stamp exists for. Any rename must stay within 8 chars, and is a wire-format
# change (the reader duplicates this literal), not a refactor.
SMALL_DATASETS_HEADER_KEY = "SMALLDAT"
SMALL_DATASETS_HEADER_COMMENT = "PYAUTO_SMALL_DATASETS active at write time"

# The cap in force in the writing process, as ``"<rows>x<cols>"``. Absent on
# every file written before this card existed -- and on every file written at
# full resolution, where there is no cap to record -- both of which readers must
# treat as "unknown" and fall back on their existing behaviour for.
#
# It exists because ``SMALLDAT`` records the wrong proposition for the question
# a reader actually asks. ``SMALLDAT = T`` means "the env var was set at write
# time", not "capped at today's cap", so
# ``autoarray.util.dataset_util._is_capped_at_the_current_cap`` has to
# corroborate the card against the measured shape of ``data.fits`` -- which
# interferometer data ``(n_visibilities, 2)`` and multi_dataset's prefixed
# ``{waveband}_data.fits`` structurally cannot do, so those families are
# re-simulated on every run. Recording the cap itself makes the card answer the
# question directly and needs no corroboration.
#
# Same 8-character ceiling as the key above, and for the same load-bearing
# reason: a 9-character keyword is silently promoted to HIERARCH and missed by
# ``header.get()``, which reads as absent -- safe, but silently un-fixes the
# case this card exists for.
SMALL_DATASETS_SHAPE_HEADER_KEY = "SMALLSHP"
SMALL_DATASETS_SHAPE_HEADER_COMMENT = "small-datasets cap at write time (rowsxcols)"


# The in-memory row order of every array PyAutoArray writes, recorded on disk.
#
# PyAutoArray holds a 2D array with row 0 at the +y (top) edge, and writes it
# to FITS in that order, so FITS pixel row 1 of a library-written file is the
# +y edge. A standard FITS image is stored the other way round (row 1 is the
# bottom, south edge when north is up). An importer that resolves orientation
# (``autoarray.structures.arrays.orientation``) must therefore never flip a file
# the library wrote itself: flipping it would mirror the image. This card is
# how it tells the two apart.
#
# The two states:
#
# - ``PYROWS = 'NATIVE'`` -- written by the PyAuto libraries through this
#   module; row 0 is the +y edge. Load unflipped, always: the default load
#   (``orientation="wcs"``) takes it as stored, whatever WCS it carries.
# - **absent** -- unknown. Written before this card existed, or by another
#   tool. Readers resolve it from what the caller declares (``orientation=``);
#   by default the file's WCS decides (north-up), and a file with neither the
#   card nor a WCS is refused (``orientation="native"`` loads it as stored).
#
# The card records what the writer did; it never decides orientation on its
# own for a file that lacks it. It is written on every HDU this module builds
# whose caller declares ``rows_native=True`` (the default), including uv /
# visibility tables of shape ``(N, 2)``; it is harmless there because their
# readers never consult it. A caller writing raw pixels whose row order was
# never resolved (an ``orientation="native"`` load of another tool's file)
# declares ``rows_native=False`` and the HDU gets no card.
#
# Same 8-character ceiling as ``SMALLDAT``, for the same load-bearing reason: a
# 9-character keyword is silently promoted to HIERARCH and missed by
# ``header.get()``, which reads as absent. Any rename is a wire-format change
# (the reader in PyAutoArray uses :func:`rows_are_native_from`), not a refactor.
NATIVE_ROWS_HEADER_KEY = "PYROWS"
NATIVE_ROWS_HEADER_VALUE = "NATIVE"
NATIVE_ROWS_HEADER_COMMENT = "row 0 is the +y edge (PyAutoArray native order)"


def stamp_native_rows(header):
    """
    Record in a FITS ``header``, in place, that its array is stored in
    PyAutoArray's native row order (row 0 is the +y edge).

    Every HDU built by :func:`hdu_list_for_output_from` (and so written by
    :func:`output_to_fits`) with ``rows_native=True`` carries this card
    (``PYROWS = 'NATIVE'``, see :data:`NATIVE_ROWS_HEADER_KEY`), so an orientation-resolving importer can
    tell a file the library wrote from a standard-order FITS image and never
    flip the former. Like ``SMALLDAT`` it is truthful by construction, because
    it is written in the same call that writes the data.

    It is not universal: files assembled by hand (PyAutoFit's aggregator,
    workspace scripts using raw astropy) and files written before this card
    existed lack it. Absence means "unknown", never "standard order".

    The card is also written on uv / visibility tables of shape ``(N, 2)``;
    their readers never consult it, so it is harmless there.

    :func:`write_hdu_list` does not stamp it, because it also accepts HDUs
    built elsewhere whose row order it cannot vouch for.

    Assignment (not ``append``) keeps it idempotent.
    """
    header[NATIVE_ROWS_HEADER_KEY] = (
        NATIVE_ROWS_HEADER_VALUE,
        NATIVE_ROWS_HEADER_COMMENT,
    )
    return header


def rows_are_native_from(header) -> Optional[bool]:
    """
    Read the native-row-order card from a FITS ``header``.

    Returns
    -------
    ``True`` if the header carries ``PYROWS = 'NATIVE'`` (written by the PyAuto
    libraries, row 0 is the +y edge), ``None`` if the card is absent (unknown:
    a legacy file or another tool's file). A card with any other value is also
    treated as ``None``: this module only ever writes ``'NATIVE'``.
    """
    if header is None:
        return None

    value = header.get(NATIVE_ROWS_HEADER_KEY)

    if isinstance(value, str) and value.strip().upper() == NATIVE_ROWS_HEADER_VALUE:
        return True

    return None


def stamp_small_datasets_regime(header):
    """
    Record the small-datasets regime in a FITS ``header``, in place.

    ``PYAUTO_SMALL_DATASETS=1`` caps simulated datasets to a reduced
    resolution. Nothing else on disk records that fact, so a dataset written
    by a capped run can survive into a later full-resolution run and be loaded
    silently -- the root cause of autolens_workspace_test#260.

    Writing the regime *here*, in the same call that writes the data, makes the
    stamp **truthful by construction**: it cannot disagree with the file it
    sits in, and there is no stamped-but-empty-directory failure mode. That is
    the property a marker file written before simulation cannot have.

    Unlike a shape heuristic it also does not depend on the data looking
    different, which is what makes it the only discriminant able to catch
    capped **interferometer** datasets: their visibility count is fixed by the
    committed uv file while the real-space grid behind it is capped, so a
    capped run writes identical ``NAXIS`` with different values and trips no
    assertion at all.

    The card is written in both regimes on every FITS written through this
    module -- which is every FITS the PyAuto libraries author, because all 18
    library write sites build their HDUList here even when they call
    ``hdu_list.writeto`` themselves. It is **not** universal, and readers must
    not assume it is: PyAutoFit's aggregator assembles some HDULists by hand
    (``autofit/aggregator/summary/aggregate_fits.py``), and workspace scripts
    that use raw astropy directly (e.g. the lenstool converter in
    autolens_workspace) write unstamped files. Those read as absent, i.e.
    unknown -- which is the safe direction, and exactly why absence must never
    be read as "full resolution".

    The three states:

    - ``SMALLDAT = T`` -- written under ``PYAUTO_SMALL_DATASETS=1`` (capped).
    - ``SMALLDAT = F`` -- written at full resolution.
    - **absent** -- unknown. Written before this stamp existed, or by another
      tool. Readers must fall back to their legacy heuristic and, above all,
      must never read absence as "full resolution".

    Recording ``F`` explicitly rather than relying on absence is the whole
    point of the always-write: it lets a reader distinguish "known full" from
    "no idea", and only the first of those is safe to act on. See
    ``autoarray.util.dataset_util.should_simulate``, whose predicate ends in
    ``shutil.rmtree``.

    Beside the regime card, a capped write also records the cap it used, as
    ``SMALLSHP = '16x16'`` (:data:`SMALL_DATASETS_SHAPE_HEADER_KEY`). ``SMALLDAT
    = T`` alone says only that the env var was set, which is not the
    proposition a reader deciding whether to reuse a dataset needs; the cap
    shape is. It is written only in the capped regime -- a full-resolution write
    has no cap to record -- so its absence means "unknown cap", never "no cap",
    and readers fall back to whatever they did before it existed.

    Assignment (not ``append``) is deliberate -- it is idempotent, so the two
    call sites below can both stamp the same header without duplicating the
    card.
    """
    from autonerves.test_mode import SMALL_DATASETS_SHAPE_NATIVE, small_datasets

    is_capped = small_datasets()

    header[SMALL_DATASETS_HEADER_KEY] = (
        is_capped,
        SMALL_DATASETS_HEADER_COMMENT,
    )

    if is_capped:
        header[SMALL_DATASETS_SHAPE_HEADER_KEY] = (
            "%dx%d" % SMALL_DATASETS_SHAPE_NATIVE,
            SMALL_DATASETS_SHAPE_HEADER_COMMENT,
        )

    return header


def _rows_native_list_from(
    rows_native: Union[bool, List[bool]], total_hdus: int
) -> List[bool]:
    """
    Expand the ``rows_native`` argument of :func:`hdu_list_for_output_from` into one bool per HDU.

    A single bool applies to every HDU; a list must give exactly one bool per HDU.
    """
    if isinstance(rows_native, (bool, np.bool_)):
        return [bool(rows_native)] * total_hdus

    rows_native = [bool(value) for value in rows_native]

    if len(rows_native) != total_hdus:
        raise ValueError(
            f"rows_native has {len(rows_native)} entries but {total_hdus} HDUs are being written: "
            "pass one bool for every HDU, or a single bool for all of them."
        )

    return rows_native


def _is_reserved_header_key(key_str) -> bool:
    """
    ``PYROWS`` is reserved: only the writer may set it, from ``rows_native``. A caller's ``header_dict`` entry with
    that key (in any case) is dropped, so metadata copied from another file can never certify or contradict the
    row order of the arrays being written.

    The key is compared as astropy stores it: surrounding whitespace and a leading ``HIERARCH`` prefix (in any case)
    are removed first, so ``"HIERARCH PYROWS"``, which astropy writes as the card ``PYROWS``, is dropped too.
    """
    if not isinstance(key_str, str):
        return False

    parts = key_str.strip().split(None, 1)

    if len(parts) == 2 and parts[0].upper() == "HIERARCH":
        keyword = parts[1].strip()
    else:
        keyword = key_str.strip()

    return keyword.upper() == NATIVE_ROWS_HEADER_KEY


def hdu_list_for_output_from(
    values_list: List[np.ndarray],
    header_dict: Optional[dict] = None,
    ext_name_list: Optional[List[str]] = None,
    rows_native: Union[bool, List[bool]] = True,
) -> fits.HDUList:
    """
    Returns the HDU list which can be used to output arrays to a .fits file.

    The output .fits files may contain multiple HDUs comprising different images. Conventionally, the first array,
    the `PrimaryHDU`, contains the 2D mask applied to the data and the remaining HDUs contain the data itself.
    The mask is used to add information to the header, for example the pixel scale of the data.

    Each HDU contains its `ext_name` in the header, which is visible when the .fits file is loaded in DS9.

    Each HDU whose ``rows_native`` entry is ``True`` is stamped ``PYROWS = 'NATIVE'`` (see
    :func:`stamp_native_rows`): its array is in PyAutoArray's in-memory row order (row 0 is the +y edge). An HDU
    whose entry is ``False`` gets no card, which readers treat as "unknown" and resolve from what the caller
    declares (``orientation=``). The caller decides, because only the caller knows where the pixels came from:
    pass ``False`` for raw pixels copied from another tool's file and loaded with ``orientation="native"``, whose
    row order the library never resolved. PyAutoArray's typed writers (``aa.output_to_fits``, ``fits_imaging``,
    ``aplt.fits_array``) read this from each array's own provenance.

    The default ``True`` keeps the behaviour of callers that do not pass the argument: every HDU is stamped. A
    stamped HDU always loads as stored: the default load (``orientation="wcs"``) and ``"native"`` take it
    unflipped, and ``orientation="north_up"`` refuses it with an ``OrientationException``. So a wrong ``True`` on
    pixels another tool stored south-up keeps them south-up on reload. To copy an external file unchanged, use
    :func:`write_hdu_list` with the original HDUs, which adds no card.

    ``PYROWS`` is a reserved key: an entry in ``header_dict`` with that key, in any case, is dropped.

    Parameters
    ----------
    values
        The 1D or 2D array that is written to fits.
    header_dict
        A dictionary of values that are written to the header of the .fits file.
    ext_name_list
        The names of the extension in the fits file, which displays in the header of the fits file and is visible
        for example when the .fits is loaded in DS9.
    rows_native
        Whether each array is in PyAutoArray's native row order, so its HDU is stamped ``PYROWS = 'NATIVE'``. One
        bool for every HDU, or a list with one bool per HDU.

    Returns
    -------
    The HDU list containing the data and its header which can then be written to .fits.

    Examples
    --------
    data = np.ones((5,5))
    noise_map = np.ones((5,5))

    hdu_list_for_output_from(
        values_list=[data, noise_map]
        header_dict={"Example": 0.5},
        ext_name_list=["data", "noise_map"],
        rows_native=[False, True],
    )
    """
    from astropy.io import fits

    rows_native_list = _rows_native_list_from(
        rows_native=rows_native, total_hdus=len(values_list)
    )

    hdu_list = []

    header = fits.Header()

    if header_dict is not None:
        for key, value in header_dict.items():
            # Convert enum to its string value if needed
            key_str = key.value if isinstance(key, Enum) else key
            if _is_reserved_header_key(key_str):
                continue
            try:
                header.append((key_str, value, ""))
            except ValueError:
                header.append((key_str, float(value), ""))

    stamp_small_datasets_regime(header)

    for i, values in enumerate(values_list):

        # Each HDU gets its own header, so the row-order card of one HDU can never leak into another.
        hdu_header = header.copy()

        if ext_name_list is not None:
            hdu_header["EXTNAME"] = ext_name_list[i].upper()

        if rows_native_list[i]:
            stamp_native_rows(hdu_header)

        # Convert from JAX
        try:
            values = np.array(values.array)
        except AttributeError:
            values = np.array(values)

        if i == 0:
            hdu_list.append(fits.PrimaryHDU(values, header=hdu_header))
        else:
            hdu_list.append(fits.ImageHDU(values, header=hdu_header))

    return fits.HDUList(hdus=hdu_list)


def output_to_fits(
    values: np.ndarray,
    file_path: Union[Path, str],
    overwrite: bool = False,
    header_dict: Optional[dict] = None,
    ext_name: Optional[str] = None,
    rows_native: bool = True,
):
    """
    Write a NumPy array to a .fits file.

    The file is stamped ``PYROWS = 'NATIVE'`` when ``rows_native`` is ``True`` (the default), declaring the array
    is in PyAutoArray's native row order (row 0 is the +y edge), so every later default load takes it as stored.
    Pass ``False`` for raw pixels copied from another tool's file and loaded with ``orientation="native"``. This
    function sees only a NumPy array, so it cannot work that out itself; ``aa.output_to_fits`` reads it from an
    ``Array2D`` or ``Mask2D``'s provenance.

    Parameters
    ----------
    values
        The numpy array of values that is written to fits.
    file_path
        The full path of the file that is output, including the file name and ``.fits`` extension.
    overwrite
        If `True` and a file already exists with the input file_path the .fits file is overwritten. If `False`, an
        error is raised.
    header_dict
        A dictionary of values that are written to the header of the .fits file. ``PYROWS`` is reserved and dropped.
    ext_name
        The name of the extension in the fits file, which displays in the header of the fits file and is visible.
    rows_native
        Whether the array is in PyAutoArray's native row order, so the file is stamped ``PYROWS = 'NATIVE'``.

    Examples
    --------
    values = np.ones((5,5))
    numpy_array_to_fits(values=values, file_path='/path/to/file/filename.fits', overwrite=True)
    """

    hdu = hdu_list_for_output_from(
        values_list=[values],
        header_dict=header_dict,
        ext_name_list=[ext_name] if ext_name is not None else None,
        rows_native=rows_native,
    )

    write_hdu_list(hdu, file_path=file_path, overwrite=overwrite)


def write_hdu_list(hdu_list, file_path, overwrite=False):
    """Write an ``HDUList`` to a FITS file, creating directories as needed.

    The primary HDU is stamped with the small-datasets regime
    (:func:`stamp_small_datasets_regime`). The native-row-order card
    (``PYROWS``) is NOT added here: this function accepts any ``HDUList``,
    including one read from another tool's standard-order file, and the card
    is an assertion about row order that only the code building the HDUs can
    make. Build library arrays with :func:`hdu_list_for_output_from`, which
    stamps it.

    Parameters
    ----------
    hdu_list
        The ``astropy.io.fits.HDUList`` to write.
    file_path : str or Path
        Full output path including ``.fits`` extension.
    overwrite : bool
        If ``True`` an existing file is replaced.
    """
    if len(hdu_list) > 0:
        stamp_small_datasets_regime(hdu_list[0].header)

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and file_path.is_file():
        file_path.unlink()
    hdu_list.writeto(file_path)


def ndarray_via_hdu_from(hdu):
    """
    Returns an ``Array2D`` by from a `PrimaryHDU` object which has been loaded via `astropy.fits`

    This assumes that the `header` of the `PrimaryHDU` contains an entry named `PIXSCALE` which gives the
    pixel-scale of the array.

    For a full description of ``Array2D`` objects, including a description of the ``slim`` and ``native`` attribute
    used by the API, see
    the :meth:`Array2D class API documentation <autoarray.structures.arrays.uniform_2d.AbstractArray2D.__new__>`.

    Parameters
    ----------
    primary_hdu
        The `PrimaryHDU` object which has already been loaded from a .fits file via `astropy.fits` and contains
        the array data and the pixel-scale in the header with an entry named `PIXSCALE`.
    origin
        The (y,x) scaled units origin of the coordinate system.

    Examples
    --------

    .. code-block:: python

        from astropy.io import fits
        import autoarray as aa

        primary_hdu = fits.open("path/to/file.fits")

        array_2d = aa.Array2D.from_primary_hdu(
            primary_hdu=primary_hdu,
        )
    """
    values = hdu.data.astype("float")
    return values


def ndarray_via_fits_from(
    file_path: Union[Path, str], hdu: int, do_not_scale_image_data: bool = False
):
    """
    Read a 2D NumPy array from a .fits file.

    Parameters
    ----------
    file_path
        The full path of the file that is loaded, including the file name and ``.fits`` extension.
    hdu
        The HDU extension of the array that is loaded from the .fits file.
    do_not_scale_image_data
        If True, the .fits file is not rescaled automatically based on the .fits header info.

    Returns
    -------
    ndarray
        The NumPy array that is loaded from the .fits file.

    Examples
    --------
    array_2d = ndarray_via_fits_from(file_path='/path/to/file/filename.fits', hdu=0)
    """
    from astropy.io import fits

    with fits.open(
        file_path, do_not_scale_image_data=do_not_scale_image_data
    ) as hdu_list:
        return ndarray_via_hdu_from(hdu_list[hdu])


def header_obj_from(file_path: Union[Path, str], hdu: int) -> Dict:
    """
    Read a 2D NumPy array from a .fits file.

    Parameters
    ----------
    file_path
        The full path of the file that is loaded, including the file name and ``.fits`` extension.
    hdu
        The HDU extension of the array that is loaded from the .fits file.
    do_not_scale_image_data
        If True, the .fits file is not rescaled automatically based on the .fits header info.

    Returns
    -------
    dict
        The header dictionary.

    Examples
    --------
    array_2d = ndarray_via_fits_from(file_path='/path/to/file/filename.fits', hdu=0)
    """
    from astropy.io import fits

    with fits.open(file_path) as hdu_list:
        return hdu_list[hdu].header





