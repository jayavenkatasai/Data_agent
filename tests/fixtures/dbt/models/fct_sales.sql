{{ config(materialized='table') }}

{# one row per order line, with the header attributes denormalised #}
{%- set discount = "l.disc_amt" -%}

select
    l.ord_ln_id,
    l.ord_id,
    h.cust_id,
    h.ord_dt,
    l.prod_id,
    l.qty,
    l.unit_prc,
    l.disc_amt,
    l.qty * l.unit_prc - l.disc_amt as net_amt
from {{ source('acme', 'sls_ord_ln') }} as l
join {{ source('acme', 'sls_ord_hdr') }} as h on l.ord_id = h.ord_id
