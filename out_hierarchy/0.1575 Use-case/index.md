## 0.1575 Use case

Following is the data setup for the use case:

- l ConstrainedSW is 0 for SFG @ CPK
- l Network lead time between PL and DC = 1 day

RM@PL.

SFG@PL

1 Day LT

SFG@DC

1 Day LT

SFG@CPK

1 Day LT

FG@CPK

1 Day LT

FG@DC

*PlanOrder. UNCONSTRNEEDDATE = 06-Mar

PlanArriv.UNCONSTRNEEDSHIPDATE =06-Mar|

PlanArriv.UNCONSTRNEEDARRIVDATE =07-Mar

NEEDSHIPDATE = 07-Mar

NEEDARRIVDATE = 08-Mar

- l Network lead time between DC to CPK = 1 day
- l Resource capacity for FG @ CPK = 50 units /day
- l Production rate for FG @ CPK = 10 NEEDSHIPDATE =09-Mar
- l Resource capacity for SFG@PL from 1st Mar to 19th Mar is 0 and from 20th Mar is 50 units/day
- l Production rate for SFG@ PL = 10

<!-- image -->

Independent demand for FG of 500 qty is placed at DC on 10th march, it translates to distribution demand at co-pack location (CPK) on 9th march due to 1 day network lead time between co-pack location and DC.

Since resource capacity for FG is defined as 50 units/day with production rate as 10 so it can produce 500 qty/day. Hence, FG is loaded on co-pack location on 8th march with 500 qty and correspondingly dependent demand is placed for SFG on 8th March of 500 qty.

As a part of planning for SFG, distribution demand at plant should have been placed on 6th March since network lead time is defined from plant to DC and DC to co-pack location is 1 day each. Due to nonavailability of resource capacity for SFG @ PL till 19th March, distribution demand steps late until 21st march and placed on 22nd march for the supply of 500 on 22nd March on DC so plan arrival is created for SFG from DC to CPK on 22nd March and from PL to DC on 21st march with

UnConstrainedNeedShipDate = 6th march and UnConstrainedNeedArrivDate = 7th march.

FG @ CPK is not stepping late due to unavailability of SFG as SFG @ CPK is defined as unconstrained so that unavailability of SFG should not impact FG planning.

Same way dependent demand on RM @ PL is placed on 20 March.

Plan Arrival

500

NEEDDATE =20-Mar

500

TNEEDSHIPDATE = 21-Mar

NÈEDARRIVDATE = 22-Mar

500

| ITE M                 | SOU RCE          | DE                    | Q TY   | NEEDSHI PDATE        | NEEDARR IVDATE       | UNCONSTRNEE DSHIPDATE   | UNCONSTRNEE DARRIVDATE   | SCHEDSH IPDATE       | SCHEDARR IVDATE     |
|-----------------------|------------------|-----------------------|--------|----------------------|----------------------|-------------------------|--------------------------|----------------------|---------------------|
| M P_ U D_ 1. 1_ SF G1 | MP_ UD_ 1.1_ PL  | ST M P_ U D_ 1. 1_ DC | 5 00   | 03-21- 2019 00:00:00 | 03-22- 2019 00:00:00 | 03-06-2019 00:00:00     | 03-07-2019 00:00:00      | 03-21- 2019 00:00:00 | 03-22-2019 00:00:00 |
| M P_ U D_ 1. 1_ SF    | MP_ UD_ 1.1_ DC  | M P_ U D_ 1. 1_ CP    | 5 00   | 03-07- 2019 00:00:00 | 03-08- 2019 00:00:00 | 03-07-2019 00:00:00     | 03-08-2019 00:00:00      | 03-22- 2019 00:00:00 | 03-23-2019 00:00:00 |
| M P_ U D_ 1. 1_ 1F G  | MP_ UD_ 1.1_ CPK | M P_ U D_ 1. 1_ DC    | 5 00   | 03-09- 2019 00:00:00 | 03-10- 2019 00:00:00 | 03-09-2019 00:00:00     | 03-10-2019 00:00:00      | 03-09- 2019 00:00:00 | 03-10-2019 00:00:00 |

