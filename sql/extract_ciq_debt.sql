select companyid, gvkey, companyname, periodenddate, filingdate, componentid,
               capitalstructuredescription, securedtypeid, convertibletypeid,
               nonrecoursetypeid, issuedcurrencyid, maturitylow, maturityyearlow,
               maturitymonthlow, maturitydaylow, maturityhigh, maturityyearhigh,
               maturitymonthhigh, maturitydayhigh, dataitemvalue, unittypeid,
               interestratetypeid, interestratelowvalue, interestratehighvalue,
               interestratebenchmarktypeid, benchmarkspreadlowvalue, benchmarkspreadhighvalue,
               latestforfinancialperiodflag, latestfilingforinstanceflag, amendmentflag,
               formtype, restatementtypeid, instancetypeid, instancetypename
        from ciq_capstrct.wrds_debt
        where periodenddate >= '{year}-01-01'
          and periodenddate < '{next_year}-01-01'
          and gvkey is not null
          and latestforfinancialperiodflag = 1
          and latestfilingforinstanceflag = 1
