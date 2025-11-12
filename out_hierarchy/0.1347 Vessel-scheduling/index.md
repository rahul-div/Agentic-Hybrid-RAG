## 0.1347 Vessel scheduling

Vessel Scheduling enables Enterprise Supply Planning to generate plans using published transportation schedules, such as those for ocean carriers and railroads. This feature provides accurate lead times for transportation modes whose travel times can vary from one departure date to another. For example: a trip between locations A and B can take five days on a vessel departing on May 10, but three days on a vessel departing on May 20, because the earlier trip includes an additional stop before its final destination.

The TransportSched table stores the imported transportation schedules. When Enterprise Supply Planning uses Sourcing for a vessel whose schedule is in TransportSched, it finds a schedule that meets the need date for the demand. If no valid schedule is available, the demand remains unmet.

Vessel Scheduling works with the Calculate Master Plan process, which tries to meet demand on time, or early, with the highest priority supply methods. If there is still unmet demand, it tries other supply methods, in priority order. If there is still unmet demand, it tries to meet the demand late, starting again with the highest priority supply method if the demand has a meet late duration (MeetLateDur) specified in the CustOrder or CustOrderHeader, or on the Calculate Master Plan process page.

