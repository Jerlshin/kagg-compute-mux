from datetime import timedelta

import pytest

from kgx import config, jobs, kapi
from tests.conftest import write_config


def test_hours_keeps_days():
    # Regression: the Kaggle SDK's to_dict() drops the days of a timedelta (45 h -> '75600s').
    assert kapi.hours(timedelta(days=1, hours=21)) == 45.0
    assert kapi.hours("162000s") == 45.0
    assert kapi.hours(3600) == 1.0
    assert kapi.hours(None) == 0.0


def test_pool_remaining_counts_reserved_time():
    p = kapi.Pool(used_h=10, reserved_h=5, total_h=30)
    assert p.remaining_h == 15
    assert kapi.Pool(40, 0, 30).remaining_h == 0


def test_check_quota_refuses_and_never_mentions_other_accounts(backend):
    backend.gpu_left = 2.0
    with pytest.raises(jobs.QuotaInsufficient) as e:
        jobs.check_quota("gpu", 1.5, backend.quota())  # 2.0 - 1.5 < 1.0 reserve
    assert e.value.code == 75
    assert "never switches" in str(e.value)
    jobs.check_quota("gpu", 0.5, backend.quota())
    jobs.check_quota(None, 100, backend.quota())


def test_tpu_uses_tpu_pool(backend):
    backend.gpu_left, backend.tpu_left = 30, 0.5
    with pytest.raises(jobs.QuotaInsufficient):
        jobs.check_quota("tpu", 0.1, backend.quota())


def test_multiple_accounts_config_is_rejected():
    write_config('\n[accounts.other]\nlabel = "x"\nusername = "y"\n')
    with pytest.raises(config.ConfigError):
        config.load()


def test_placeholder_username_is_rejected():
    from kgx import paths
    paths.CONFIG.write_text('[account]\nlabel = "main"\nusername = "your-kaggle-username"\n')
    config.load.cache_clear()
    with pytest.raises(config.ConfigError):
        config.account()


def test_timeouts():
    assert jobs.job_timeout_s(None, None) is None
    assert jobs.job_timeout_s("gpu", None) == 2 * 3600
    assert jobs.job_timeout_s("gpu", 1.5) == 5400
    with pytest.raises(jobs.JobError):
        jobs.job_timeout_s("gpu", 10)
    with pytest.raises(jobs.JobError):
        jobs.job_timeout_s("gpu", 0)
