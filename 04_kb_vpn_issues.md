# Knowledge Base: VPN Connection Issues

## Quick checks
1. Confirm the user has a working internet connection without the VPN.
2. Check the VPN client version. Versions older than 5.2 are no longer supported.
3. Ask the user to restart the VPN client and try a different gateway region.

## Common error codes
- **Error 809**: A firewall or home router is blocking the VPN tunnel. Ask the user to try a mobile hotspot. If it works, the home network blocks UDP 500 and 4500.
- **Error 691**: Wrong credentials or an expired password. Direct the user to the password reset article.
- **Error 800**: The VPN server is unreachable. Check the status page and escalate to the Network Team if several users report it.

## Escalation
Escalate to the Network Team when three or more users report the same error within an hour, as this suggests a gateway outage and should be raised as P2-High.
