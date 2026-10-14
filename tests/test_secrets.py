"""Source credentials at rest: encrypted in the ops database, masked for pages, key generated once."""

from cryptography.fernet import Fernet

from kp.common.secrets import MASK, SecretBox, load_key, mask_config


def test_seal_and_open_round_trip_and_legacy_plain_configs():
    box = SecretBox(Fernet.generate_key())
    cfg = {"url": "postgresql+psycopg://alice:s3cret@db.example.com:5432/shop", "schemas": ["public"]}
    stored = box.seal(cfg)
    assert set(stored) == {"enc"} and "s3cret" not in stored["enc"]
    assert box.open(stored) == cfg
    assert box.open(cfg) == cfg  # written before encryption existed


def test_a_different_key_cannot_open_the_token():
    sealed = SecretBox(Fernet.generate_key()).seal({"url": "sqlite:///x.db"})
    other = SecretBox(Fernet.generate_key())
    try:
        other.open(sealed)
    except ValueError as e:
        assert "secret key" in str(e)
    else:
        raise AssertionError("opened with the wrong key")


def test_mask_hides_url_passwords_and_secret_fields_only():
    masked = mask_config({"url": "mysql://bob:hunter2@h/db", "path": "/data", "api_key": "k", "nested": {"token": "t"},
                          "schemas": ["a"]})
    assert masked == {"url": f"mysql://bob:{MASK}@h/db", "path": "/data", "api_key": MASK,
                      "nested": {"token": MASK}, "schemas": ["a"]}
    assert mask_config({"enc": "gAAAA"}) == {}


def test_key_file_is_generated_once_and_reused(tmp_path):
    first = load_key(tmp_path)
    assert (tmp_path / "secret.key").exists() and load_key(tmp_path) == first
    assert load_key(tmp_path, configured=Fernet.generate_key().decode()) != first


def test_platform_stores_sources_encrypted_and_opens_them_for_connectors(fresh, data_dir):
    fresh.create_workspace("w")
    url = f"sqlite:///{data_dir / 'acme.db'}"
    fresh.add_source("w", "db", "sql", {"url": url})
    raw = fresh.ops.list_sources("w")[0]["config"]
    assert set(raw) == {"enc"} and url not in str(raw)
    assert fresh.sources("w")[0]["config"] == {"url": url}
    assert fresh.connector("w", "db").sql_dialect == "sqlite"
    try:
        fresh.test_source("w", "bad", "sql", {"url": "sqlite:///C:/definitely/missing/dir/x.db"})
    except Exception as e:  # noqa: BLE001 - the driver's own message is what the page shows
        assert str(e)
    else:
        raise AssertionError("a bad source must fail its connection test")
