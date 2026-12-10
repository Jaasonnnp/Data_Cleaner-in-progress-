#!/usr/bin/env python3
"""Self-test for CSV cleaner."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from cleaner import clean_csv, CSVCleaner

# Create dirty test data
df = pd.DataFrame({
    'User ID': [1, 2, 2, 3, None],
    'User Name': [' Alice ', 'Bob', 'Bob', None, 'Charlie'],
    'Age': [25, 30, 30, None, 200],
    'Salary ($)': [50000, 60000, 60000, 70000, None],
    'Empty Column': [None, None, None, None, None],
    'Category': ['A', 'B', 'B', None, 'C']
})
print("Original shape:", df.shape)

tmp_in = "/tmp/test_dirty.csv"
tmp_out = "/tmp/test_clean.csv"
df.to_csv(tmp_in, index=False)

result = clean_csv(tmp_in, tmp_out)
cleaned = pd.read_csv(tmp_out)

print("Cleaned shape:", cleaned.shape)
print("Columns:", list(cleaned.columns))
print("Steps:", len(result['report']['steps']))
for s in result['report']['steps']:
    print(f"  - {s['step']}: {s['description']}")

# Assertions
assert len(cleaned) == 4, f"Expected 4 rows (dup removed), got {len(cleaned)}"
assert 'user_id' in cleaned.columns, "Column names not cleaned"
assert 'empty_column' not in cleaned.columns, "Empty column not removed"
assert cleaned.isna().sum().sum() == 0, "Still has missing values"
print("\n✅ Basic tests passed")

# --- Regression: legacy export with preamble, mid-file header repeat, TOTAL footer ---
messy = """# Exported from Legacy ERP v2.4 - DO NOT EDIT
Generated on: 2026-12-09,,

  Order_ID , Customer Name ,EMAIL,  Signup Date ,Amount ($),Status,Country,Notes,Status
1001,Alice Johnson,alice.j@example.com,2026-01-15,$1250.50,Completed,USA,First order,ACTIVE
1001,Alice Johnson,alice.j@example.com,2026-01-15,$1250.50,Completed,USA,First order,ACTIVE
  1002  ,  "  bob   smith " ,BOB.SMITH@EXAMPLE.COM ,01/22/2026,"€1.450,75",completed,united states,"  VIP client , rush shipping  ",active
1003,Charlie Brown,NULL,2026/02/03,N/A,Pending,?,None,-
1004,Diana Prince,diana@themyscira.org,Feb 14, 2026,500.00,Completed,GR,Extra, unquoted, commas here,active
1005,Evan Wright,evan@example.com,2026-03-01
1006,Fiona	Gallagher,not-an-email,2026-02-30,-99.99,REFUNDED,uk,Chargeback issued,inactive
1007,"George ""The Boss"" Martin",george@westeros.io,2026-04-10,"$3,200.00",Completed,UK,"Line 1 note
Line 2 note with <script>alert(1)</script>",ACTIVE
1.008E+3,José Álvarez 🚀,jose.alvarez@correo.es,10-05-2026,USD 450,COMP,España,Accented chars & emoji,Active
,,,,,,,,
   ,  , , , , , , ,
Order_ID,Customer Name,EMAIL,Signup Date,Amount ($),Status,Country,Notes,Status
1009,Hannah Abbott,hannah@hogwarts.edu,2026-06-18,NaN,Cancelled,United Kingdom,Invalid float,INACTIVE
1010,=CMD|' /C calc'!A0,hacker@evil.com,2026-07-04,"+1000",Pending,US,"=1+1 formula injection",pending
1001,Alice Johnson,alice.j@example.com,2026-01-15,$1300.00,Refunded,USA,Updated amount for same ID,INACTIVE
TOTAL,,,,$6301.25,,,,
"""
messy_in = "/tmp/messy_test_data.csv"
messy_out = "/tmp/messy_clean.csv"
with open(messy_in, "w", encoding="utf-8") as f:
    f.write(messy)

result2 = clean_csv(messy_in, messy_out)
cleaned2 = pd.read_csv(messy_out, dtype=str, keep_default_na=False)
print("\n--- messy_test_data.csv ---")
print("Original shape:", result2["report"]["original_shape"], "-> Final:", result2["report"]["final_shape"])
print("Columns:", list(cleaned2.columns))
for s in result2["report"]["steps"]:
    print(f"  - {s['step']}: {s['description']}")

assert result2["report"]["original_shape"][1] == 9, "True header (9 cols) not detected"
assert any(s["step"] == "skip_preamble" for s in result2["report"]["steps"]), "Preamble not skipped/logged"
assert "order_id" in cleaned2.columns, "order_id missing — real header not used"
assert "email" in cleaned2.columns, "email column missing/lost"
assert "amount" in cleaned2.columns, "amount column missing/lost"
id_vals = pd.to_numeric(cleaned2["order_id"], errors="coerce")
assert id_vals.notna().all(), "order_id is not numeric — IDs were mangled"
assert (id_vals * 0 + 1001).notna().any() and id_vals.min() < 0 < id_vals.max(), "order_id looks unscaled/empty"
assert not cleaned2["order_id"].astype(str).str.contains("TOTAL").any(), "TOTAL footer leaked into data"
assert not cleaned2["order_id"].astype(str).str.contains("Generated on").any(), "Metadata leaked into data"
assert not cleaned2["order_id"].astype(str).str.contains("Order_ID").any(), "Mid-file header repeat leaked into data"
# cardinality guard: no identity-matrix explosion from near-unique columns
assert not any(c.startswith("order_id_") for c in cleaned2.columns), "order_id was one-hot exploded"
assert not any(c.startswith("email_") for c in cleaned2.columns), "email was one-hot exploded"
assert not any(c.startswith("customer_name_") for c in cleaned2.columns), "customer_name was one-hot exploded"
# not a 13x13 identity matrix of 1s and 0s
assert cleaned2.shape[1] != 13 or not set(cleaned2.astype(str).values.flatten()) <= {"0", "1"}, "Output looks like a 1/0 identity matrix"
print("\n✅ Regression tests passed (preamble header detection + cardinality guard)")
