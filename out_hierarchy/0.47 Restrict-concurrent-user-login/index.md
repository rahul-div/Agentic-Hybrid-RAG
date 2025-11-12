## 0.47 Restrict concurrent user login

1. Navigate to System Properties workflow.
2. Select Login in the properties drop-down list.
3. Set restrict\_concurrent\_user\_login property to true.
4. Click Save .
5. Restart the server.

On server restart, if the user has an active session and tries to log into another session, the following error message is displayed:

'There is already an active session using this username.'

The user will not be allowed to proceed further.

The session information will be cleared only on successful logout, session time out, browser window close and on server restart.

