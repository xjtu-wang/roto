import numpy as np
import pytest

from roto.g1 import r3_metrics as metrics
from roto.scale import audit
from roto.scale.targets import KEYS


def test_own_columns_and_speed_ignore_conflicting_team_columns():
    t = np.arange(400)/120.
    z = np.zeros((len(t), 22, 3))
    z[:, 20, 0] = np.exp(-((t-1.65)/.17)**2)
    p = np.zeros((len(t), 14, 3))
    p[:, audit.ENDS] = z[:, KEYS]
    array = dict(ownW=np.zeros((len(t), 2)), ownA=np.zeros((len(t), 2)), ownBase=np.zeros(len(t)),
                 ownRelW=np.zeros((len(t), 2)), ownRelA=np.zeros((len(t), 2)), ownKnee=np.zeros((len(t), 2)))
    for key in ("wrist", "ankle", "relativeW", "relativeA", "relKnee", "kneePos", "base", "travelW",
                "travelA", "speedErr", "speedPhase", "top", "flank", "curve"):
        array[key] = np.full((len(t), 2), 500.)
    peaks = metrics.own_arrays(array, p, t, z, [dict(unit="mm", high_error=2., left_error=-1.,
                                                   right_error=4., curve_rmse=3.)])
    assert peaks and all(e["hit"] for e in peaks)
    np.testing.assert_array_equal(array["top"], [2.])
    np.testing.assert_array_equal(array["flank"], [1., 4.])
    np.testing.assert_array_equal(array["curve"], [3.])
    for key, value in array.items():
        if key not in ("speedHit", "top", "flank", "curve"):
            np.testing.assert_array_equal(value, 0.)
    z[1, 20, 0] += .03
    with pytest.raises(AssertionError):
        metrics.own_arrays(array, p, t, z, [])


def test_rare_contact_does_not_mask_missing_data():
    assert metrics.contact_metrics([])["source_slide_net_error_mm"] is None
