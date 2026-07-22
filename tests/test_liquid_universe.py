from sparsealpha.liquid_universe import stable_asset_bucket


def test_stable_asset_bucket_is_deterministic_and_disjoint():
    assets = ["000001", "000002", "600000", "688001"]
    first = {asset: stable_asset_bucket(asset, 2) for asset in assets}
    second = {asset: stable_asset_bucket(asset, 2) for asset in reversed(assets)}
    assert first == second
    assert set(first.values()).issubset({0, 1})
