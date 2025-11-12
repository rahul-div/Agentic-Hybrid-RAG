## 0.1571 Data setup:

- l ConstrainedSw is 0 for SFG1 @CPK and SFG2 @CPK
- l BOM:DrawType = 2
- l Network lead time between CPK &amp; DC = 1 day
- l Network lead time between PL &amp; DC = 1 day
- l Resource capacity for FG @CPK = 24 units/day
- l Production rate for FG @CPK = 10

Date Qty

D9

500

Need

Date

400

0 160

600

240

MIN - 400

INC - 200

DRAWTYPE - 2

MSL - 7D

SLD - 14D

ConstrDepDmd

SFG2 @ CPK

RM1 @ PL

SFG1 @ PL

SFG1 @ DC

RM2 @ PL||

SFG2 @ PL|

SFG2 @ DC

- l Min Qty on production method for FG @CPK = 400

SFG1 @ CPK

- l Inc Qty on production method for FG @CPK = 200

FG @ CPK

120

240

240/

- l Resource capacity for SFG1, SFG2 @PL = 24 units/day

SFG1 @ CPK

FG @ DC

ProjOH for SGF1 @ CPK

- l Production rate for SFG1, SFG2 @PL = 10
- l Min Qty on production method for SFG1, SFG2 @PL = 400
- l Inc Qty on production method for SFG1, SFG2 @PL = 200

Let us consider that the independent demand for FG of 500 quantity is placed at DC on 09 March. It translates to distribution demand of 600 quantity due to lot size at co-pack location on 08 March and dependent demand is placed of 600 quantity on 06 March.

Since resource capacity for FG is defined as 24 units/day with production rate as 10, it can produce 240 quantity/day. Hence, FG is loaded at co-pack location from 06 to 08 March with 120, 240, and 240 quantity respectively and dependent demand is placed correspondingly for SFG1 and SFG2 on 06 March 12 PM of 600 quantity.

As a part of planning for SFG1, distribution demand at plant should have been placed on 04 March, 12:00 PM since network lead time is defined from plant to DC and DC to co-pack location is 1 day each. Due to unavailability of resource capacity for SFG1 @PL, distribution demand steps late until 08 March and creates supply of 400 quantity each on 11 March and 13 March respectively.

FG @CPK does not step late due to unavailability of SFG1 @CPK as this BOM is defined as unconstrained, so that unavailability of SFG1 does not impact FG planning.

In the same way, dependent demand on RM1 @PL is placed on 07 and 09 March for 400 quantity respectively.

