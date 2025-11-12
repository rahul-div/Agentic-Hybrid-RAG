## 2.659 Rolling Enabled

Select this check box to run the Build Transportation Loads process with a rolling dispatch date.

If this option is selected, the process runs multiple times, stopping after running for the length of time specified in Duration. For each run after the first, the process resets Dispatch Date to:

Dispatch Date from the previous run + MustGo Horizon

MustGo horizon = Network:MustGoDays or, if that column is blank, the duration specified in Must go duration on the process launch page.

