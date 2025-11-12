## 0.1444 Reset the Optimize Production Changeover plan results

Run the Publish OPC process in the reset mode to reset the data created by the process in the publish mode. This helps in unconstraining Enterprise Supply Planning in terms of changeover loss between production families and production family sequencing logic. The Publish OPC process in the reset mode performs the following tasks:

- l Deletes all calendar capacity (CalData rows) effective later than the start date until Duration.
- l Inserts calendar capacity (CalData rows) effective later than the start date until the duration so that CalData:Avail is equal to the respective critical resource maximum capacity for the buckets between the start date until duration.
- l Deletes the changeover loss records from the ResLoadDetail table created by the Publish process in publish mode.

Note : You need to specify the start date and duration in the Publish OPC process page.

