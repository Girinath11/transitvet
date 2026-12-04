from transitvet import places


def test_known_places():
    assert 'Chennai' in places.describe(13.08, 80.27)
    assert 'India' in places.describe(10.94, 76.74)
    assert places.describe(0.0, -140.0).startswith('far from any town')


def test_bad_input():
    assert places.describe(float('nan'), 0.0) == ''
