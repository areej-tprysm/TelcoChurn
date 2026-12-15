# Retrieval evaluation

Recall@5 = proportion of questions for which the expected source section appears in the top five.

| Method | Questions | Recall@5 |
|---|---:|---:|
| dense | 25 | 1.000 |
| bm25 | 25 | 0.920 |
| hybrid | 25 | 1.000 |
| hybrid_rerank | 25 | 1.000 |

## Per-question results

| # | Expected section | Dense | BM25 | Hybrid | Hybrid + rerank |
|---:|---|---:|---:|---:|---:|
| 1 | `ACCOUNT::create_account` | 1 | 1 | 1 | 1 |
| 2 | `ACCOUNT::delete_account` | 1 | 1 | 1 | 1 |
| 3 | `ACCOUNT::edit_account` | 1 | 0 | 1 | 1 |
| 4 | `ACCOUNT::recover_password` | 1 | 1 | 1 | 1 |
| 5 | `ACCOUNT::registration_problems` | 1 | 0 | 1 | 1 |
| 6 | `ACCOUNT::switch_account` | 1 | 1 | 1 | 1 |
| 7 | `ORDER::cancel_order` | 1 | 1 | 1 | 1 |
| 8 | `CANCEL::check_cancellation_fee` | 1 | 1 | 1 | 1 |
| 9 | `CONTACT::contact_customer_service` | 1 | 1 | 1 | 1 |
| 10 | `CONTACT::contact_human_agent` | 1 | 1 | 1 | 1 |
| 11 | `DELIVERY::delivery_options` | 1 | 1 | 1 | 1 |
| 12 | `DELIVERY::delivery_period` | 1 | 1 | 1 | 1 |
| 13 | `FEEDBACK::complaint` | 1 | 1 | 1 | 1 |
| 14 | `FEEDBACK::review` | 1 | 1 | 1 | 1 |
| 15 | `INVOICE::check_invoice` | 1 | 1 | 1 | 1 |
| 16 | `INVOICE::get_invoice` | 1 | 1 | 1 | 1 |
| 17 | `ORDER::change_order` | 1 | 1 | 1 | 1 |
| 18 | `ORDER::place_order` | 1 | 1 | 1 | 1 |
| 19 | `PAYMENT::check_payment_methods` | 1 | 1 | 1 | 1 |
| 20 | `PAYMENT::payment_issue` | 1 | 1 | 1 | 1 |
| 21 | `REFUND::check_refund_policy` | 1 | 1 | 1 | 1 |
| 22 | `REFUND::get_refund` | 1 | 1 | 1 | 1 |
| 23 | `REFUND::track_refund` | 1 | 1 | 1 | 1 |
| 24 | `SHIPPING::change_shipping_address` | 1 | 1 | 1 | 1 |
| 25 | `SUBSCRIPTION::newsletter_subscription` | 1 | 1 | 1 | 1 |
