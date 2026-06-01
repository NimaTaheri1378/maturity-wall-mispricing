select master_deal_no, master_deal_date, principalamount, coupon, cusip, cusip9,
               currency, finalmaturity, finalmaturity_yyyy, maturity, maturity_yyyy,
               ds_ticker, ticker, security, description, sicp, sicdesc, nation,
               moody, sp, proceedsoversold, total, totdolamt, totgrossmil, yield,
               year, main_tranche, tranche_id, package_id, assettype_print
        from tr_sdc_ni.wrds_ni_details
        where master_deal_date >= '{year}-01-01'
          and master_deal_date < '{next_year}-01-01'
