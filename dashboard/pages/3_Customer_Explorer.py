import streamlit as st
import pandas as pd
import requests

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login

API_URL = "http://localhost:8000"
API_TOKEN = "ZIMNAT_SECRET_2026"

# -------------------------------------------------------------------
# CLEAN CONSTANT LISTS
# -------------------------------------------------------------------

BRANCH_CODES = [
    "1X1H", "UAOD", "748L", "E5SW", "XX25", "ZFER", "30H5", "9F9T",
    "O67J", "94KC", "49BM", "BOAS", "X23B", "EU3L", "O4JC"
]

OCCUPATION_CODES = [
    "2A7I", "QZYX", "BP09", "NO3L", "0OJM", "UJ5T", "0KID", "SST3", "RUFT",
    "B3QW", "P4MD", "BPSA", "B8W8", "OPVX", "PKW3", "0B60", "5FPK", "N2ZZ",
    "6E4H", "F57O", "J9SY", "WMTK", "YMGT", "6PE7", "31JW", "SS6D", "9IM8",
    "U37O", "4W0D", "R44Q", "JI64", "PMAI", "73AC", "ZKQ3", "Y1WG", "IQFS",
    "I31I", "U9RX", "7UDQ", "VREH", "XHJD", "Q6J6", "2YAO", "TUN1", "WSID",
    "OYQF", "Q57T", "C8F6", "LQ0W", "3NHZ", "APO0", "IE90", "S9KU", "K5LB",
    "F35Z", "2JHV", "Q0LY", "2R78", "1NFK", "JHU5", "SF1X", "JSAX", "L4PL",
    "T6AB", "00MO", "E39I", "V4XX", "GWEP", "C1E3", "31GG", "FSXG", "WE7U",
    "2HLT", "6XXU", "6YZA", "WIWP", "H1K7", "DPRV", "GVZ1", "8HRZ", "WV7U",
    "5JRZ", "7KM4", "9HD1", "RY9B", "IJ01", "2BE6", "XC1N", "RE69", "BWBW",
    "44SU", "7G9M", "734F", "HAXM", "7UHW", "NSJX", "KPG9", "OQMY", "NQW1",
    "WVQF", "K5GV", "INEJ", "VZN9", "RSN9", "UC7E", "0PO7", "6KYM", "1MSV",
    "3X46", "1H8Y", "FJBW", "JS7M", "A793", "DZRV", "ZCQR", "DE5D", "SSTX",
    "PSUY", "AQIB", "834U", "WSRG", "XVMH", "JQH3", "AIIN", "K0DL", "LGTN",
    "CV2C", "W3Y9", "RXV3", "QS0L", "738L", "MU16", "0S50", "FSWO", "LAYD",
    "L1P3", "UBBX", "N7K2", "PWCW", "QQUP", "2XZ1", "9IP9", "8Y24", "CAAV",
    "LLLH", "JN20", "IUT9", "74BF", "IZ77", "W1X2", "WE0G", "X1JO", "I2OD",
    "QJID", "DHSN", "QX54", "IX8T", "2US6", "VVTC", "ZWPL", "ZA1S", "BX9E",
    "NFJH", "MEFQ", "1MB4", "1DT6", "Q231", "RM3L", "9B5B", "JUIP", "Q2L0",
    "9FA1", "RF6M", "2G86", "0SH6", "7UWC", "820B", "BFD1", "YX47", "A4ZC",
    "IMHI", "CYDC", "FLNZ", "Y7G1", "E5PF", "GZA8", "S96O", "DD8W", "EE5R",
    "AIDS", "3YQ1", "0VYC", "HTQS", "PJR4", "NDL9", "Z7PM", "2346", "HJF4",
    "4M0E", "PPNK", "2686", "1YKL", "KNVN", "5LNN", "374O", "QQVA", "NX5Y",
    "URYD", "M0WG", "5OVC", "GQ0N", "CEL6", "2MBB", "KBWO", "ONY7", "VYSA",
    "KUPK", "OME4", "R7GL", "1AN5", "HSVE", "BER4", "OEH6", "P2K2", "6SKY",
    "RH2K", "ZHC2", "W3ZV", "FLXH", "6LKA", "UYDZ", "YJXM", "59QM"
]

OCCUPATION_CATEGORY_CODES = [
    "T4MS", "90QI", "56SI", "JD7X", "L44T", "AHH5"
]

# -------------------------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------------------------

st.title("Customer Explorer: Recommendation Engine")
require_login()

train = load_train()

def call_api(payload):
    headers = {"Authorization": f"Bearer {API_TOKEN}"}
    r = requests.post(f"{API_URL}/predict", json=payload, headers=headers)
    r.raise_for_status()
    return r.json()

existing_ids = ["None"] + sorted(train["ID"].unique().tolist())
existing = st.selectbox("Load Customer from Training Set:", existing_ids)

if existing != "None":
    cust = train[train["ID"] == existing].iloc[0]
    cid = existing
    join_date = pd.to_datetime(cust["join_date"])
    sex = cust["sex"]
    marital_status = cust["marital_status"]
    birth_year = int(cust["birth_year"])
    branch_code = cust["branch_code"]
    occupation_code = cust["occupation_code"]
    occupation_cat = cust["occupation_category_code"]
    #owned = {p: bool(cust[p]) for p in PRODUCT_COLS]
    owned = {p: bool(cust[p]) for p in PRODUCT_COLS}

else:
    cid = st.text_input("Customer ID", value="DEMO123")
    join_date = st.date_input("Join Date")
    sex = st.selectbox("Sex", ["M", "F"])
    marital_status = st.selectbox("Marital Status", ["M", "S", "U", "D", "W"])
    birth_year = st.number_input("Birth Year", min_value=1940, max_value=2010, value=1985)

    branch_code = st.selectbox("Branch Code", BRANCH_CODES)
    occupation_code = st.selectbox("Occupation Code", OCCUPATION_CODES)
    occupation_cat = st.selectbox("Occupation Category Code", OCCUPATION_CATEGORY_CODES)

    owned = {p: st.checkbox(p, value=False) for p in PRODUCT_COLS}

top_k = st.slider("Top K recommendations", 3, 10, 5)

if st.button("Get Recommendations"):
    payload = {
        "customers": [{
            "ID": cid,
            "join_date": join_date.strftime("%m/%d/%Y"),
            "sex": sex,
            "marital_status": marital_status,
            "birth_year": int(birth_year),
            "branch_code": branch_code,
            "occupation_code": occupation_code,
            "occupation_category_code": occupation_cat,
            "products_owned": {k: int(v) for k, v in owned.items()},
        }],
        "top_k": top_k
    }
    try:
        response = call_api(payload)
        recs = response["recommendations"][cid]
        rec_df = (pd.DataFrame(list(recs.items()),
                               columns=["Product", "Score"])
                  .sort_values("Score", ascending=False))
        st.success("Recommendations generated successfully.")
        st.dataframe(rec_df)
    except Exception as e:
        st.error(f"Error calling API: {e}")