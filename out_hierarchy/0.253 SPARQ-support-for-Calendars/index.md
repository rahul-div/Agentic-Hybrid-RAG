## 0.253 SPARQ support for Calendars

SPARQ supports calendar definitions in Cal, CalPattern and CalAttribute. The following calendar types and attributes are supported in SPARQ.

| Calendar Usage       |   Type | Attribute                       | Support Ranges   | Table Mapping                                                |
|----------------------|--------|---------------------------------|------------------|--------------------------------------------------------------|
| Arrival and Shipping |      6 | 1 - Open 0 - Closed             | No               | NETWORK.SHIPCAL/ARRIVCAL, SOURCING.SHIPCAL/ARRIVCAL          |
| Resource Capacity    |     10 | 6, 7, 8, 9 - Capacity 10 - Cost | Yes              | RES.CAL, RES.HORIZONCAL                                      |
| Working              |     11 | 1 - Open 0 - Closed             | No               | LOC.WORKINGCAL                                               |
| Yield                |     16 | 25                              | No               | PRODUCTIONYIELD.YIELDCAL BOM.YIELDCAL                        |
| Production Rate      |     17 | 26                              | No               | PRODUCTIONSTEP.PRODRATECAL                                   |
| Supply Inventory     |     18 | 27                              | Yes              | SKUPLANNINGPARAM.SUPPINVCAL                                  |
| Lead Time Efficiency |     21 | 33                              | No               | PRODUCTIONMETHOD.LeadTimeEffcnyCal NETWORK.LeadTimeEffcnyCal |
| Price                |     22 | 44                              | No               | SKUDEMANDPARAM.PRICECAL                                      |
| Supply Material      |     23 | 31                              | Yes              | PURCHMETHOD.SUPPCAL                                          |

Range calendars : In range calendar the value is applicable for the range defined in the pattern. This is applicable only to Resource Capacity and Supply Material. This type of calendars support range patterns like DAYSOFWEEK, EVERYNDAYS, DAYSOFMONTH, DAYOFYEAR and so on.

The default interpretation for these calendars in SPARQ is that the value in the CALATTRIBUTE.VALUE column corresponds to Full Week or N Days range or Full Month. To change the interpretation to Daily that is the value applicable only to that day, set the USE\_DAILY\_CALENDAR property to true in SRE\_ NODE\_CONFIG\_PROPS properties.

For example, if you define a DAYS\_OF\_WEEK calendar for Monday and Thursday, and the resource capacity as 100 units for a resource. If USE\_DAILY\_CALENDAR property is set to false, for every week two buckets are created with 100 units from Monday to Wednesday and 100 units from Thursday to Sunday. If supply plan starts any day from Monday to Wednesday then it will consume the capacity from first bucket (Monday to Wednesday) and supply plan that starts from Thursday to Sunday will consume the capacity from the second bucket (Thursday to Sunday).

If USE\_DAILY\_CALENDAR property is set to true, for every week four buckets are created with 100 units for Monday, 0 units from Tuesday to Wednesday, 100 units for Thursday, 0 units from Friday to Sunday. If supply plans starts on Monday then it will consume the capacity from the Monday bucket and if supply plan starts on Thursday then it can consume the capacity only from the Thursday bucket. The supply plans that are started on any other days are shorted or delayed if the build ahead limit is not defined.

Horizon Calendars : This is used for supporting LPOpt plans. If the flag LPOptGenerateCalendarSw is on, then LPOpt outputs a different set of capacity calendars and populates the name to RES.HORIZONCAL. In case this field is populated, then SPARQ reads this calendar instead of RES.CAL. This syncs up the capacity buckets in LPOpt and SPARQ. In absence of this there will be lot of starting infeasibilities in the LPOpt plan when imported to SPARQ. This feature is supported only if there are no overtime capacity modeled in LPOpt.

If Base Planning is used in SPARQ, HORIZONCAL should be BLANK.

