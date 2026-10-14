{{ config(materialized='view') }}

select
    ord_id,
    cust_id,
    ord_dt
from {{ source('acme', 'sls_ord_hdr') }}
