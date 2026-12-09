# Employer Tiers (template)

Copy this file to `profile/employer_tiers.md` and fill it in. It is used for Block C
(Employer Quality): Agent 1 finds the hiring employer's tier here, caps Block C at that
tier's ceiling, then scores within the ceiling using the points you list below.

An employer that is not listed is "Unknown" and Block C is capped at the Unknown
ceiling (4.0). If you list no employers, every role is Unknown, so composites come out
up to about 1.0 lower. Either list the employers you care about, or set
`block_c_employer_quality` to 0 in `config/score_weights.json` (and raise other weights
so they still add up to 1.0).

---

## Block C Score Ceilings

The ceilings are set only here. Change them if you want.

| Tier | Block C ceiling |
|------|-----------------|
| Tier 1 | 10.0 |
| Tier 2 | 8.5 |
| Tier 3 | 7.0 |
| Tier 4 | 5.5 |
| Unknown employer | 4.0 |

Within the ceiling, score based on:
- (What makes an employer better for you, for example: strength in your field,
  product or engineering culture, growth in Singapore and the region.)

---

## Tier 1 -- Your top targets

- (Employer names, grouped if you like, for example "Large tech firms: ...")

## Tier 2 -- Strong targets

-

## Tier 3 -- Acceptable

-

## Tier 4 -- Only if the role is very good

-
