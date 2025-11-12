## 0.1573 Data setup:

400

0 160

400

D23 400

240

160

D16 400

D25

240

D18

400

400

600

1600

240

D18 12PM

240

120

60d

D11 12PM

600

600

600

600

D23

600

120

240

240 +

5-Mar 6-Mar 7-Mar 8-Mar 9-Mar

600

- l ConstrainedSw = 0 for SFG1 @CPK
- l BOM:DrawType = 2
- l Minimum shelf life = 7 Days
- l Shelf life duration = 14 Days
- l Network lead time between CPK &amp; DC = 1 day
- l Network lead time between PL &amp; DC = 1 day
- l Resource capacity for FG @CPK = 24 units/day
- l Production rate for FG @CPK = 10
- l Min Qty on production method for FG @CPK = 400
- l Inc Qty on production method for FG @CPK = 200
- l Resource capacity for SFG1, SFG2 @PL = 24 units/day
- l Production rate for SFG1, SFG2 @PL = 10
- l Min Qty on production method for SFG1, SFG2 @PL = 400
- l Inc Qty on production method for SFG1, SFG2 @PL = 200

Let us consider that the independent demand for FG of 500 quantity is placed at DC on 09 March which has demand expiration date as 16 March (Need date + MSL). It translates to distribution demand of 600 quantity due to lot size at co-pack location on 08 March, which carries similar demand expiration date and dependent demand is placed of 600 quantity on 06 March with demand expiration date as 13 March.

Since resource capacity for FG is defined as 24 units/day with production rate as 10, it can produce 240 quantity/day. Hence, FG is loaded on co-pack location from 06 to 08 March with 120, 240 and 240 quantity respectively and creates plan order of 600 quantity with expiration date of 23 March (09 March + 14 days).

As a part of planning for SFG1, distribution demand at plant should have been placed on 04 March, 12:00 PM, since network lead time is defined from plant to DC and DC to co-pack location is 1 day each. Due to unavailability of resource capacity for SFG1 @PL, distribution demand steps late until 08 March and creates supply of 400 quantity each on 11 March and 13 March which carries expiration date of 23 March and 25 March respectively.

FG @CPK does not step late due to unavailability of SFG1 @CPK as this BOM is defined as unconstrained, so that unavailability of SFG1 does not impact FG planning.

