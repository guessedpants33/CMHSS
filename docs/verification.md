# How I checked my work

I split the checks into two parts because I don’t have the original corpus. First, I used mocked Guardian responses to check that the collector resumes across pages, drops duplicate articles and completes both queries. Then I used 60 synthetic articles to exercise dataset preparation, topic modelling, classification, similarity, co-occurrence and VADER sentiment scoring.

Both checks passed on Python 3.12.16. The tests check that the expected outputs contain data. I haven’t tested live collection with a Guardian API key or reproduced my historical results. I’ve kept the charts from my report separate from the outputs you generate locally.
