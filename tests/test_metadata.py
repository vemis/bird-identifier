import pytest

from birdid.data import metadata

CSV = """id,gen,sp,ssp,en,type,sex,stage,q,length,date,uploaded,rec,cnt,loc,lat,lon,also,lic,url,file_name
924149,Parus,major,,Great Tit,call,,,A,0:37,2024-06-24,2024-07-31,Grzegorz Lorek,Poland,Somewhere,51.9,16.1,,https://creativecommons.org/licenses/by-nc-sa/4.0/,https://xeno-canto.org/924149,XC924149.wav
1000,Turdus,merula,,Common Blackbird,song,,,B,0:20,2020-04-01,2020-05-01,Jane Doe,Czech Republic,Elsewhere,50.0,14.4,Parus major,https://creativecommons.org/publicdomain/zero/1.0/,https://xeno-canto.org/1000,XC1000.mp3
5,Erithacus,rubecula,,European Robin,song,,,A,0:10,2010-04-01,2010-05-01,John Roe,Germany,Here,52.5,13.4,,https://creativecommons.org/licenses/by-nc-nd/2.5/,https://xeno-canto.org/5,XC5.mp3
"""


@pytest.fixture
def md(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(CSV)
    return metadata.load_metadata(path)


def test_indexed_by_int_id_and_sorted(md):
    assert list(md.index) == [5, 1000, 924149]


def test_derived_columns(md):
    assert md.loc[924149, "species"] == "Parus major"
    assert md.loc[1000, "recordist"] == "Jane Doe"
    assert md.loc[1000, "also"] == "Parus major"
    assert md.loc[5, "ssp"] == ""  # missing values stay empty strings, not NaN


def test_species_list_fixed_order(md):
    assert metadata.species_list(md) == ["Erithacus rubecula", "Parus major", "Turdus merula"]


def test_attribution(md):
    assert metadata.attribution(md, 924149) == \
        "XC924149, Grzegorz Lorek, CC BY-NC-SA 4.0, https://xeno-canto.org/924149"
    assert metadata.attribution(md, 1000).split(", ")[2] == "CC0 1.0"
    assert metadata.attribution(md, 5).split(", ")[2] == "CC BY-NC-ND 2.5"


def test_audio_path(md, tmp_path):
    assert metadata.audio_path(md, 1000, tmp_path) == tmp_path / "XC1000.mp3"
