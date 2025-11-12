## 0.1569 Data setup:

- l ConstrainedSw = 0 for SFG1 @CPK and SFG2 @CPK
- l BOM:DrawType = 2
- l Network lead time between CPK and DC = 1 day
- l Network lead time between PL and DC = 1 day
- l Resource capacity for FG @CPK = 24 units/day
- l Production rate for FG @CPK = 10
- l Resource capacity for SFG1, SFG2 @PL = 24 units/day
- l Production rate for SFG1, SFG2 @PL = 10

Let us consider that the independent demand for FG of 500 quantity is placed at DC on 09 March. It translates to distribution demand at co-pack location on 08 March due to 1-day network lead time between co-pack location and DC.

Since resource capacity for FG is defined as 24 units/day with production rate as 10, it can produce 240 quantity per day. Hence, FG is loaded at co-pack location from 06 to 08 March with 20, 240 and 240 quantity respectively and dependent demand is placed correspondingly for SFG1 and SFG2 of 500 quantity on 06 March, 10:00 PM.

As a part of planning for SFG1, distribution demand at plant should have been placed on 04 March, 10:00 PM, since network lead time is defined from plant to DC and DC to co-pack location as 1 day each. Due to unavailability of resource capacity for SFG1 @PL, distribution demand steps late until 08 March and creates supply of 240 on 09 March, 240 on 10 March, and 20 on 11 March respectively.

FG @CPK is not stepping late due to unavailability of SFG1 as SFG1 @CPK is defined as unconstrained, so that unavailability of SFG1 does not impact FG planning.

In the same way, dependent demand on RM1 @PL is placed from 07 to 09 March for 240, 240 and 20 quantity respectively.

za0 zaot

20

500

MIN - 400

INC - 200

SKU

DRAWTYPE - 2

FG@ CPK

SFG1 @ PL

SFG1 @ PL

SFG1 @ PL

SFG2@ PL

ConstrDepDmd

SFG1 @ CPK

SFG2 @ CPK

FG @ DC

ProiOH for SGF1 @ CPK

Planorder

Sched

Start Date

RM1 @ PL

D6 10 PM

SFG1 @ PL

D7

D8

DepdmdStatic

Start Sched

Item

Loc

400

SFG1 |CPK

Date

Date Qty

D6

400

RM2 @ PL|

500

SFG2 @ PL||

240

10PM |D12

400

240

160

240

RM1

PL

D7

D7

D9

D10 240

FG @ DC

Plan Arrival

Need Need Sched Sched

Ship Arriv Ship Arriv QTY

D9

D10

D9

D10

500

600

240

120

SFG1 @ CPK| D5

D6

As part of planning for SFG2, since resource capacity is available to produce SFG2, dependent demand is placed on SFG2 @CPK on 06 March, 10:00 PM and distribution demand on 04 March, 10:00 PM for SFG2 @PL due to 2 days network lead time. Dependent demand on RM2 @PL is placed on 02 March, 8:00 PM for 500 quantity, so that it creates supply of 40 quantity on D2, 240 quantity on D3, and 220 quantity on D4 respectively. D6 400 600

SFG2@ CPK D5

<!-- image -->

