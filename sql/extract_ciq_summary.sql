select companyid, gvkey, companyname, periodenddate, filingdate,
               financialinstanceid, latestforfinancialperiodflag, latestfilingforinstanceflag,
               totoutstbalcommercialpaper, outstandingbalrrevolvingcredit,
               outstandingbaltermloans, totsrdbt, totsubdbt, srbondsandnotes,
               subordinatedbondsandnotes, convertibledbttot, secureddbt, unsecureddbt,
               nonrecoursedbt, totbankdbt, longtermdbt, totrevolvingcreditpct,
               tottermloans, totsecureddbtpct, totunsecureddbtpct,
               principalamtdbtoutstanding, totundrawncredit
        from ciq_capstrct.wrds_summary
        where periodenddate >= '{year}-01-01'
          and periodenddate < '{next_year}-01-01'
          and gvkey is not null
          and latestforfinancialperiodflag = 1
          and latestfilingforinstanceflag = 1
