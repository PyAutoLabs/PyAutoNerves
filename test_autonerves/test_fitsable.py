import pytest

from astropy.io import fits
import numpy as np
import os
from pathlib import Path

from autonerves import conf
from autonerves import fitsable

test_path = Path(__file__).resolve().parent

test_data_path = Path(__file__).resolve().parent / "files"


def create_fits(fits_path, array):
    fits_path = Path(fits_path)
    if fits_path.exists():
        os.remove(fits_path)

    hdu_list = fits.HDUList()

    hdu_list.append(fits.ImageHDU(array))

    hdu_list.writeto(f"{fits_path}")



def test__ndarray_via_fits_from():
    arr = fitsable.ndarray_via_fits_from(
        file_path=test_data_path / "3x3_ones.fits", hdu=0
    )

    assert (arr == np.ones((3, 3))).all()

    arr = fitsable.ndarray_via_fits_from(
        file_path=test_data_path / "4x3_ones.fits", hdu=0
    )

    assert (arr == np.ones((4, 3))).all()


def test__output_to_fits():
    file_path = test_data_path / "array_out.fits"

    if file_path.exists():
        os.remove(file_path)

    arr = np.array([[10.0, 30.0, 40.0], [92.0, 19.0, 20.0]])

    fitsable.output_to_fits(arr, file_path=file_path)

    array_load = fitsable.ndarray_via_fits_from(file_path=file_path, hdu=0)

    assert (arr == array_load).all()


def test__output_to_fits__header_dict():
    file_path = test_data_path / "array_out.fits"

    if file_path.exists():
        os.remove(file_path)

    arr = np.array([[10.0, 30.0, 40.0], [92.0, 19.0, 20.0]])

    fitsable.output_to_fits(arr, file_path=file_path, header_dict={"A": 1})

    header = fitsable.header_obj_from(file_path=file_path, hdu=0)

    assert header["A"] == 1


def test__fits_readers_close_their_file_handles():
    """Regression: `fits.open` without close leaked file handles, emitting
    `ResourceWarning: unclosed file` throughout every downstream repo that
    loads FITS via these helpers."""
    import gc
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        fitsable.ndarray_via_fits_from(
            file_path=test_data_path / "3x3_ones.fits", hdu=0
        )
        fitsable.header_obj_from(file_path=test_data_path / "3x3_ones.fits", hdu=0)
        gc.collect()


def test__header_obj_from():
    header_obj = fitsable.header_obj_from(
        file_path=test_data_path / "3x3_ones.fits", hdu=0
    )

    assert isinstance(header_obj, fits.header.Header)
    assert header_obj["BITPIX"] == -64


"""
__small-datasets regime stamp (PyAutoNerves#153)__

`PYAUTO_SMALL_DATASETS=1` caps simulated datasets to a reduced resolution.
Nothing else on disk records that, so a capped dataset can survive into a later
full-resolution run and be loaded silently (autolens_workspace_test#260). The
stamp records the regime in the same call that writes the data, which makes it
truthful by construction and -- unlike a shape heuristic -- able to catch
corruption that leaves the shape unchanged.

Both funnels are covered below because they are genuinely separate paths:
`output_to_fits` builds and writes in one call, while the multi-HDU dataset
writers in PyAutoArray build via `hdu_list_for_output_from` and write via
`write_hdu_list`, never touching `output_to_fits`.
"""

KEY = fitsable.SMALL_DATASETS_HEADER_KEY


def _stamp(file_path, hdu=0):
    with fits.open(file_path) as hdu_list:
        return hdu_list[hdu].header.get(KEY)


def test__output_to_fits__stamps_the_regime(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "small.fits")
    assert _stamp(tmp_path / "small.fits") is True

    monkeypatch.delenv("PYAUTO_SMALL_DATASETS", raising=False)
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "full.fits")
    assert _stamp(tmp_path / "full.fits") is False


def test__stamp_is_written_in_both_regimes__absence_is_never_full(
    tmp_path, monkeypatch
):
    # The full regime is recorded EXPLICITLY as F rather than by omission.
    # That is the whole point: a reader can then tell "known full" from "no
    # idea", and only the first is safe to act on. If F were encoded as
    # absence, every legacy dataset would masquerade as full resolution and
    # the original bug would come straight back.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "0")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "zero.fits")

    assert KEY in fits.open(tmp_path / "zero.fits")[0].header
    assert _stamp(tmp_path / "zero.fits") is False


def test__stamp_round_trips_as_a_fits_boolean_not_a_string(tmp_path, monkeypatch):
    # Readers distinguish True/False/absent and must never coerce: bool("F")
    # is True. Pin the on-disk type so a future change to the header-writing
    # path cannot silently downgrade the card to a string or a float.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "t.fits")

    value = fits.open(tmp_path / "t.fits")[0].header[KEY]
    assert isinstance(value, bool)
    assert "SMALLDAT=                    T" in str(
        fits.open(tmp_path / "t.fits")[0].header.cards[KEY]
    )


def test__multi_hdu_funnel__stamps_every_hdu(tmp_path, monkeypatch):
    # The path PyAutoArray's fits_imaging/fits_interferometer take when given a
    # single `file_path` -- it bypasses output_to_fits entirely.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    hdu_list = fitsable.hdu_list_for_output_from(
        values_list=[np.ones((4, 4)), np.zeros((4, 4))],
        ext_name_list=["data", "noise_map"],
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "dataset.fits")

    assert _stamp(tmp_path / "dataset.fits", hdu=0) is True
    assert _stamp(tmp_path / "dataset.fits", hdu=1) is True


def test__write_hdu_list__stamps_an_hdu_list_built_elsewhere(tmp_path, monkeypatch):
    # write_hdu_list is the terminal write, so it must stamp even an HDUList
    # this module did not construct -- `hdu_list_for_output_from` is publicly
    # re-exported as `aa.hdu_list_for_output_from`, so callers can and do build
    # their own.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    hdu_list = fits.HDUList([fits.PrimaryHDU(np.ones((4, 4)))])
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "raw.fits")

    assert _stamp(tmp_path / "raw.fits") is True


def test__stamp_does_not_disturb_header_dict_entries(tmp_path, monkeypatch):
    # The stamp rides alongside the mask's PIXSCAY/PIXSCAX/ORIGINY/ORIGINX
    # cards; it must not displace or overwrite any of them.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    fitsable.output_to_fits(
        np.ones((4, 4)),
        file_path=tmp_path / "h.fits",
        header_dict={"PIXSCAY": 0.5, "PIXSCAX": 0.5, "ORIGINY": 0.0, "ORIGINX": 0.0},
    )

    header = fits.open(tmp_path / "h.fits")[0].header
    assert header["PIXSCAY"] == 0.5
    assert header["PIXSCAX"] == 0.5
    assert header[KEY] is True


def test__stamp_is_idempotent_across_both_funnels(tmp_path, monkeypatch):
    # hdu_list_for_output_from and write_hdu_list BOTH stamp, and output_to_fits
    # goes through both. Assignment (not append) keeps that from duplicating the
    # card -- a duplicate would make header[KEY] ambiguous.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "once.fits")

    header = fits.open(tmp_path / "once.fits")[0].header
    assert len([c for c in header.cards if c.keyword == KEY]) == 1


def test__stamp_key_stays_within_the_fits_standard_card_limit():
    # Not stylistic. A 9-char keyword is silently promoted to a HIERARCH card
    # by astropy rather than raising, and header.get() by the short name then
    # returns None -- which readers treat as "unknown regime" and fall back to
    # the shape heuristic. An over-long key would therefore not fail loudly, it
    # would quietly un-fix the interferometer case. Pin the ceiling.
    assert len(KEY) <= 8
    assert KEY == KEY.upper()


def test__header_dict_cards_carry_no_junk_comment(tmp_path):
    # Regression: the comment was passed as the LIST [""], which astropy does not
    # reject -- it str()s it -- so every header_dict card on disk read
    # `PIXSCAY = 0.1 / ['']`. Cosmetic, but it shipped in every Imaging dataset
    # the stack wrote and rendered for anyone opening a PyAuto FITS in DS9 or
    # astropy. Pin the comment empty so the wart cannot come back.
    fitsable.output_to_fits(
        np.ones((4, 4)),
        file_path=tmp_path / "h.fits",
        header_dict={"PIXSCAY": 0.1, "ORIGINY": 0.0},
    )

    header = fits.open(tmp_path / "h.fits")[0].header

    assert header["PIXSCAY"] == 0.1
    assert header.comments["PIXSCAY"] == ""
    assert header.comments["ORIGINY"] == ""
    assert "[" not in str(header.cards["PIXSCAY"])

    # The regime stamp keeps its real comment -- this is about junk, not about
    # removing every comment.
    assert fitsable.SMALL_DATASETS_HEADER_COMMENT in str(header.cards[KEY])


"""
__small-datasets cap shape card (PyAutoNerves#159)__

`SMALLDAT = T` records that the env var was set at write time, which is not the
proposition a reader deciding whether to reuse a dataset asks -- that one is
"capped at today's cap". `autoarray.util.dataset_util` had to corroborate the
card against the measured shape of `data.fits`, which interferometer data
`(n_visibilities, 2)` and multi_dataset's prefixed `{waveband}_data.fits`
structurally cannot do, so those families re-simulated on every run. `SMALLSHP`
records the cap itself, so no corroboration is needed.
"""

SHAPE_KEY = fitsable.SMALL_DATASETS_SHAPE_HEADER_KEY


def _cap_card(file_path, hdu=0):
    with fits.open(file_path) as hdu_list:
        return hdu_list[hdu].header.get(SHAPE_KEY)


def test__capped_write__records_the_cap_in_force(tmp_path, monkeypatch):
    from autonerves.test_mode import SMALL_DATASETS_SHAPE_NATIVE

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "small.fits")

    assert _cap_card(tmp_path / "small.fits") == "%dx%d" % SMALL_DATASETS_SHAPE_NATIVE


def test__full_resolution_write__omits_the_card(tmp_path, monkeypatch):
    # A full-resolution write has no cap to record, so the card is absent --
    # which readers must treat as "unknown cap", exactly as they treat every
    # file written before the card existed. Writing something like "none" here
    # would give a reader a value to compare and a way to get it wrong.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "0")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "full.fits")

    assert _cap_card(tmp_path / "full.fits") is None

    monkeypatch.delenv("PYAUTO_SMALL_DATASETS", raising=False)
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "unset.fits")

    assert _cap_card(tmp_path / "unset.fits") is None


def test__cap_card_round_trips_as_a_string_readable_by_the_short_key(
    tmp_path, monkeypatch
):
    # The 8-character ceiling is load-bearing: a 9-character keyword is
    # silently promoted to a HIERARCH card, which `header.get(SHORT_KEY)` then
    # misses and every reader treats as absent -- a silent un-fix, not a
    # failure. Pin both the key length and the on-disk type.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    fitsable.output_to_fits(np.ones((4, 4)), file_path=tmp_path / "t.fits")

    assert len(SHAPE_KEY) <= 8

    with fits.open(tmp_path / "t.fits") as hdu_list:
        value = hdu_list[0].header[SHAPE_KEY]

    assert isinstance(value, str)


def test__multi_hdu_funnel__records_the_cap_on_every_hdu(tmp_path, monkeypatch):
    # The path PyAutoArray's fits_imaging/fits_interferometer take -- the one
    # the interferometer datasets that motivated this card are written by.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    hdu_list = fitsable.hdu_list_for_output_from(
        values_list=[np.ones((4, 4)), np.zeros((4, 4))],
        ext_name_list=["data", "noise_map"],
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "dataset.fits")

    from autonerves.test_mode import SMALL_DATASETS_SHAPE_NATIVE

    expected = "%dx%d" % SMALL_DATASETS_SHAPE_NATIVE

    assert _cap_card(tmp_path / "dataset.fits", hdu=0) == expected
    assert _cap_card(tmp_path / "dataset.fits", hdu=1) == expected


def test__stamping_twice_is_idempotent(tmp_path, monkeypatch):
    # Both call sites in this module stamp the same header; assignment (not
    # append) must keep that from duplicating either card.
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    header = fits.Header()
    fitsable.stamp_small_datasets_regime(header)
    fitsable.stamp_small_datasets_regime(header)

    assert [card.keyword for card in header.cards].count(SHAPE_KEY) == 1
    assert [card.keyword for card in header.cards].count(KEY) == 1


"""
__native row order card (PyAutoArray#738)__

Every FITS the libraries write stores its array with row 0 at the +y edge, the
reverse of a standard north-up FITS image. `PYROWS = 'NATIVE'` records that, so
an orientation-resolving importer never flips (and so mirrors) a file the
library wrote itself. Absence means unknown.
"""

ROWS_KEY = fitsable.NATIVE_ROWS_HEADER_KEY


def test__native_rows_key_stays_within_the_fits_standard_card_limit():
    assert len(ROWS_KEY) <= 8


def test__output_to_fits__stamps_native_rows(tmp_path):
    fitsable.output_to_fits(np.ones((2, 3)), file_path=tmp_path / "a.fits")

    header = fitsable.header_obj_from(file_path=tmp_path / "a.fits", hdu=0)

    assert header[ROWS_KEY] == "NATIVE"
    assert fitsable.rows_are_native_from(header) is True


def test__multi_hdu_funnel__stamps_native_rows_on_every_hdu(tmp_path):
    hdu_list = fitsable.hdu_list_for_output_from(
        values_list=[np.ones((2, 2)), np.zeros((2, 2))],
        ext_name_list=["data", "noise_map"],
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "multi.fits")

    for hdu in (0, 1):
        header = fitsable.header_obj_from(file_path=tmp_path / "multi.fits", hdu=hdu)
        assert fitsable.rows_are_native_from(header) is True


def test__write_hdu_list__does_not_stamp_an_hdu_list_built_elsewhere(
    tmp_path,
):
    # An HDUList from another tool (e.g. a standard-order north-up image copied
    # through) must not be certified as PyAutoArray native rows: that would make
    # a later orientation="wcs" load refuse a file it could read before the copy.
    hdu_list = fits.HDUList(
        [fits.PrimaryHDU(np.ones((2, 2))), fits.ImageHDU(np.ones((2, 2)))]
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "raw.fits")

    for hdu in (0, 1):
        header = fitsable.header_obj_from(file_path=tmp_path / "raw.fits", hdu=hdu)
        assert ROWS_KEY not in header
        assert fitsable.rows_are_native_from(header) is None


def test__native_rows_stamp_is_idempotent_across_both_funnels(tmp_path):
    hdu_list = fitsable.hdu_list_for_output_from(values_list=[np.ones((2, 2))])
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "twice.fits")

    header = fitsable.header_obj_from(file_path=tmp_path / "twice.fits", hdu=0)

    assert list(header.keys()).count(ROWS_KEY) == 1


def test__rows_are_native_from__absent_card_is_unknown(tmp_path):
    create_fits(tmp_path / "plain.fits", np.ones((2, 2)))

    header = fitsable.header_obj_from(file_path=tmp_path / "plain.fits", hdu=0)

    assert fitsable.rows_are_native_from(header) is None
    assert fitsable.rows_are_native_from(fits.Header()) is None
    assert fitsable.rows_are_native_from(None) is None


def test__output_to_fits__rows_native_false__writes_no_card(tmp_path):
    fitsable.output_to_fits(
        np.ones((2, 3)), file_path=tmp_path / "a.fits", rows_native=False
    )

    header = fitsable.header_obj_from(file_path=tmp_path / "a.fits", hdu=0)

    assert ROWS_KEY not in header
    assert fitsable.rows_are_native_from(header) is None
    # The regime card is independent of row order and is still written.
    assert fitsable.SMALL_DATASETS_HEADER_KEY in header


def test__multi_hdu_funnel__rows_native_false__no_card_on_any_hdu(tmp_path):
    hdu_list = fitsable.hdu_list_for_output_from(
        values_list=[np.ones((2, 2)), np.zeros((2, 2)), np.ones((3, 3))],
        ext_name_list=["data", "noise_map", "psf"],
        rows_native=False,
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "multi.fits")

    for hdu in (0, 1, 2):
        header = fitsable.header_obj_from(file_path=tmp_path / "multi.fits", hdu=hdu)
        assert ROWS_KEY not in header
        assert fitsable.SMALL_DATASETS_HEADER_KEY in header


def test__multi_hdu_funnel__rows_native_list__stamps_per_hdu(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    hdu_list = fitsable.hdu_list_for_output_from(
        values_list=[np.ones((2, 2)), np.zeros((2, 2)), np.ones((3, 3))],
        ext_name_list=["data", "noise_map", "psf"],
        rows_native=[False, True, False],
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "mixed.fits")

    expected = {0: None, 1: True, 2: None}

    for hdu, native in expected.items():
        header = fitsable.header_obj_from(file_path=tmp_path / "mixed.fits", hdu=hdu)
        assert fitsable.rows_are_native_from(header) is native
        assert header[fitsable.SMALL_DATASETS_HEADER_KEY] is True
        assert fitsable.SMALL_DATASETS_SHAPE_HEADER_KEY in header

    # The per-HDU headers are independent: EXTNAME is not shared either.
    assert [h.header["EXTNAME"] for h in hdu_list] == ["DATA", "NOISE_MAP", "PSF"]


def test__multi_hdu_funnel__rows_native_list_of_wrong_length__raises():
    with pytest.raises(ValueError):
        fitsable.hdu_list_for_output_from(
            values_list=[np.ones((2, 2)), np.zeros((2, 2))],
            rows_native=[True],
        )


@pytest.mark.parametrize(
    "key", ["PYROWS", "pyrows", "PyRows", "HIERARCH PYROWS", "hierarch pyrows"]
)
def test__header_dict_cannot_set_the_reserved_native_rows_key(tmp_path, key):
    hdu_list = fitsable.hdu_list_for_output_from(
        values_list=[np.ones((2, 2)), np.zeros((2, 2))],
        header_dict={key: "NATIVE", "PIXSCALE": 0.1},
        rows_native=[False, True],
    )
    fitsable.write_hdu_list(hdu_list, file_path=tmp_path / "reserved.fits")

    header_0 = fitsable.header_obj_from(file_path=tmp_path / "reserved.fits", hdu=0)
    header_1 = fitsable.header_obj_from(file_path=tmp_path / "reserved.fits", hdu=1)

    assert ROWS_KEY not in header_0
    assert list(header_1.keys()).count(ROWS_KEY) == 1
    assert header_1[ROWS_KEY] == "NATIVE"

    for header in (header_0, header_1):
        assert header["PIXSCALE"] == 0.1
        assert fitsable.SMALL_DATASETS_HEADER_KEY in header

    # A caller cannot contradict a True stamp with a junk value either.
    fitsable.output_to_fits(
        np.ones((2, 2)),
        file_path=tmp_path / "junk.fits",
        header_dict={key: "REVERSED"},
    )
    header = fitsable.header_obj_from(file_path=tmp_path / "junk.fits", hdu=0)
    assert header[ROWS_KEY] == "NATIVE"
