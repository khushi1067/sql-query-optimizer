import pytest
from optimizer.data import inspect_csv, normalize_headers, DatasetError, infer_types
import pandas as pd


def test_valid_csv():
    preview = inspect_csv(b"id,amount,day\n1,2.50,2025-01-01\n2,3.00,2025-01-02\n", "sales.csv")
    assert preview.pg_types == {"id": "BIGINT", "amount": "NUMERIC", "day": "DATE"}
    assert len(preview.dataframe) == 2


def test_headers_normalized():
    assert normalize_headers(["Order ID", "Order ID", "123 points"]) == ["order_id", "order_id_2", "col_123_points"]


@pytest.mark.parametrize("filename,data", [
    ("orders.xlsx", b"col\n1\n"),
    ("orders.csv", b""),
    ("orders.csv", b"id,id\n1,2\n"),
    ("orders.csv", b"\xff\xfe"),
    ("orders.csv", b"col\n"),
])
def test_invalid_uploads(filename,data):
    with pytest.raises(DatasetError):
        inspect_csv(data,filename)


def test_leading_zero_identifier_stays_text():
    frame = pd.DataFrame({"zip": ["00123", "00456"]})
    assert infer_types(frame)["zip"] == "TEXT"


@pytest.mark.parametrize("name", ["customers", "sales2026", "employee_data", "a" * 40])
def test_valid_table_names(name):
    from optimizer.data import validate_table_name

    assert validate_table_name(name) == name


@pytest.mark.parametrize("name", [
    "", "Customers", "_sales", "1sales", "sales orders", "sales;drop", "public.sales",
    "select", "current_user", "pg_class", "optimizer_data", "a" * 41, "ds_" + "a" * 32,
])
def test_invalid_table_names(name):
    from optimizer.data import validate_table_name

    with pytest.raises(DatasetError):
        validate_table_name(name)


@pytest.mark.parametrize(("filename", "name"), [
    ("Customer Orders.CSV", "customer_orders"),
    ("2026 Sales.csv", "dataset_2026_sales"),
    ("Select.csv", "data_select"),
    ("!.csv", "dataset"),
])
def test_table_name_defaults(filename, name):
    from optimizer.data import default_table_name

    assert default_table_name(filename) == name


def test_same_friendly_name_has_distinct_physical_tables(monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from optimizer import db
    from optimizer.data import create_dataset

    conn = MagicMock()

    @contextmanager
    def connect():
        yield conn

    monkeypatch.setattr(db, "upload_connection", connect)
    preview = inspect_csv(b"id\n1\n", "input.csv")
    first = create_dataset(preview, "input.csv", "customers")
    second = create_dataset(preview, "input.csv", "customers")
    assert first["friendly_name"] == second["friendly_name"] == "customers"
    assert first["table"] != second["table"]
    assert first["table"] in conn.execute.call_args_list[0].args[0].as_string()
    assert second["table"] in conn.execute.call_args_list[2].args[0].as_string()


def test_workspace_imports_multiple_csvs_and_requires_confirmed_delete(monkeypatch):
    from io import BytesIO
    from unittest.mock import Mock

    from app import create_app
    from optimizer import config, data

    monkeypatch.delenv("OPTIMIZER_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("OPTIMIZER_FRONTEND_ORIGIN", raising=False)
    monkeypatch.setattr(config, "uploader_url", lambda: "postgresql://fixture")
    fixtures = {
        "customers": b"customer_id,region\n1,East\n",
        "orders": b"order_id,customer_id\n10,1\n",
        "products": b"product_id,sku\n5,A\n",
        "order_items": b"order_id,product_id,quantity\n10,5,2\n",
    }

    def persist(preview, filename, name):
        physical = "ds_" + format(list(fixtures).index(name), "032x")
        return {
            "table": physical, "friendly_name": name, "display_name": filename,
            "rows": len(preview.dataframe), "columns": list(preview.pg_types.items()),
            "preview": preview.dataframe.head(10),
        }

    create = Mock(side_effect=persist)
    delete = Mock()
    monkeypatch.setattr(data, "create_dataset", create)
    monkeypatch.setattr(data, "remove_dataset", delete)
    client = create_app().test_client()
    client.environ_base["HTTP_X_OPTIMIZER_CLIENT"] = "1"

    def upload(action, source, name=None):
        body = {"file": (BytesIO(fixtures[source]), source.title() + ".csv")}
        if name is not None:
            body["name"] = name
        return client.post(f"/api/{action}", data=body)

    assert upload("inspect", "customers").json["name"] == "customers"
    create.assert_not_called()
    assert upload("import", "customers", "select").status_code == 400
    assert upload("import", "customers", "customers").status_code == 200
    assert create.call_args.args[1:] == ("Customers.csv", "customers")
    assert upload("import", "orders", "customers").status_code == 400
    for name in ("orders", "products", "order_items"):
        assert upload("import", name, name).status_code == 200
    assert create.call_count == 4
    state = client.get("/api/workspace").json
    assert set(state["tables"]) == set(fixtures)
    assert len(state["relationships"]) == 3
    assert client.post("/api/delete", json={"name": "orders"}).status_code == 400
    delete.assert_not_called()
    deleted = client.post("/api/delete", json={"name": "orders", "confirmed": True})
    assert set(deleted.json["tables"]) == {"customers", "products", "order_items"}
    delete.assert_called_once_with("ds_" + format(1, "032x"))


def test_workspace_index_metadata_is_scoped_and_omits_physical_identifiers(monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import Mock

    from optimizer import db

    physical = "ds_" + "a" * 32
    other = "ds_" + "b" * 32
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [
        (physical, "btree", True, False, ["customer_id", None]),
    ]

    @contextmanager
    def connect():
        yield conn

    monkeypatch.setattr(db, "read_connection", connect)
    assert db.workspace_indexes({"sales": physical, "customers": other}) == {
        "sales": [{"method": "btree", "unique": True, "partial": False,
                   "key_columns": ["customer_id", "(expression)"]}],
        "customers": [],
    }
    assert conn.execute.call_args.args[1] == ("optimizer_data", [physical, other])
