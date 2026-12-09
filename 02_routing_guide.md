# Ticket Routing Guide

Correct routing at the first touch is the biggest factor in meeting SLA. Mis-routed tickets are re-assigned on average 1.6 times and take noticeably longer to resolve.

## Routing table
- **Password Reset, Software Install, Hardware Fault** go to **Service Desk L1**.
- **VPN Issue, Network Outage** go to the **Network Team**.
- **Application Error** goes to **Application Support**.
- **Database Performance** goes to the **Database Team**.
- **Phishing Report** goes to the **Security Team**. Phishing reports must never be handled by L1 beyond the initial triage.

## Common routing mistakes
1. VPN problems sent to Application Support because the user reports "the app will not open".
2. Phishing reports closed by L1 as "user education" without Security review.
3. Slow database queries logged as generic Application Error.

## Tip
If the user mentions a database, query timeout or report that will not load, route to the Database Team first and let them redirect if needed.
