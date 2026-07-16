# Captions API

_Sample corpus file — replace with real Natipost docs before W2._

## Generating a caption

POST a JSON body to `/v1/captions` with an `image_url` and an optional `tone`
field. Supported tones are `neutral`, `playful`, and `professional`. If `tone` is
omitted, `neutral` is used. The endpoint returns a `caption` string and a
`request_id`.

## Rate limits

The Captions API is rate limited per API key. Growth keys allow 60 requests per
minute; Scale keys allow 300 requests per minute. Exceeding the limit returns HTTP
429 with a `Retry-After` header indicating how many seconds to wait.

## Content classification

Every generated caption is passed through a content classifier before it is
returned. Captions flagged as unsafe are withheld and the response sets
`"flagged": true` with no caption text. Classification adds roughly 200ms per
request.
