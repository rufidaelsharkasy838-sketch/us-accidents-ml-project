import pandas as pd
from src.preprocessing import engineer
from src.data_loader import time_split

def test_engineer_removes_leakage():
    df=pd.DataFrame({"Start_Time":["2022-01-01"],"End_Time":["2022-01-02"],"ID":["x"],"Severity":[2],"State":["CA"],"Start_Lat":[1.0],"Start_Lng":[2.0]})
    x=engineer(df,include_target=False)
    assert "End_Time" not in x and "ID" not in x and "Severity" not in x
    assert "start_hour" in x

def test_time_split_disjoint():
    df=pd.DataFrame({"Start_Time":["2020-01-01","2022-02-01","2023-01-01"]})
    a,b,c=time_split(df)
    assert int(a.sum()+b.sum()+c.sum())==3
    assert not bool((a&b).any() or (a&c).any() or (b&c).any())
