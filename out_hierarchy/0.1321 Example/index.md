## 0.1321 Example :

RM1 -&gt; INT1 -&gt; INT3 -&gt; FG

RM2 -&gt; INT2 -&gt; INT3 -&gt; FG

RM3 -&gt; INT4 -&gt; INT6 -&gt; FG

RM3 -&gt; INT5 -&gt; INT6 -&gt; FG

The above shows a two level alternate structure where:

- l INT3 can be produced using INT1 (Primary) or INT2
- l INT6 can be produced using INT4 (Primary) or INT5
- l FG can be produced using INT3 (Primary) or INT6

Consider that there is 100 units WIP on INT2 and INT6 and 1000 units WIP on RM1 while the demand is 1000. Then, WIP on INT6 will be flushed but on INT2 will not be flushed.

So the demand will be satisfied using 100 units from INT6 and 900 units from RM1. WIP on INT2 remains as excess after the demand planning.

