from mnemiq.store.bootstrap import init_store


def test_init_store_loads_the_one_extension_the_store_uses_and_is_idempotent(tmp_path):
    p = str(tmp_path / "semantic.duckdb")
    con = init_store(p)
    exts = {
        r[0]
        for r in con.execute(
            "SELECT extension_name FROM duckdb_extensions() WHERE loaded"
        ).fetchall()
    }
    assert "fts" in exts and "vss" not in exts
    con.close()
    con2 = init_store(p)
    ver = con2.execute("SELECT count(*) FROM enrichment_version").fetchone()[0]
    assert ver == 0
    con2.close()
