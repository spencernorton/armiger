"""Work titles and release years read from torrent names. All names are invented."""
from __future__ import annotations

import time
import unittest

from armiger.foundry.title_reader import read_title, read_year

FILM, TV = False, True
TITLES = [
    # Site adverts before or after the title
    ("[ www.Example.com ] - Silver Harbor", FILM, "Silver Harbor"),
    ("Silver Harbor (www.example.tv)", FILM, "Silver Harbor"),
    ("【示例剧集网发布 www.EXAMPLE.com】星河往事.第二季[第08集][简繁英字幕].2024.2160p.WEB-DL", TV, "星河往事"),
    ("Glass Orchard.影视 地址发布页 www.example.net 收藏不迷路", FILM, "Glass Orchard"),
    ("SAMPLETV 晨曦之歌 EP04.mp4", TV, "晨曦之歌"),
    ("www.example-site.company - Paper Lantern (2025) 720p HDRip.mkv", FILM, "Paper Lantern"),
    # Films without a year
    ("Winter Bridge 4 [Fullscreen].mkv", FILM, "Winter Bridge 4"),
    ("Winter.Bridge.DVDSCR.German.XViD-GRP", FILM, "Winter Bridge"),
    ("Winter Bridge - Multisubs", FILM, "Winter Bridge"),
    ("星河往事_bd.mp4", FILM, "星河往事"),
    ("Winter Bridge DVD-9_Custom", FILM, "Winter Bridge"),
    ("Winter Bridge AVC 1080p", FILM, "Winter Bridge"),
    ("Winter Bridge 720р 60fps HDTVRip CD2.avi", FILM, "Winter Bridge"),
    ("Northern Lights Castellano-Ingles+Subt H264 E-AC3 1080p", FILM, "Northern Lights"),
    ("Зимний мост MVO (Режиссерская версия).avi", FILM, "Зимний мост"),
    # Fansub groups and leading brackets
    ("[SubGrp][星河往事][Hoshikawa Story][05][BIG5][1080p][MP4]", TV, "星河往事"),
    ("[SubGrp] Silver Harbor - 05 VOSTFR (CR) [WEB 720p]", TV, "Silver Harbor"),
    ("[SubGrp]_Silver_Harbor_11_HDTV_1080.mkv", TV, "Silver Harbor"),
    ("[SubGrp] 星河往事 / Silver Harbor [05]", TV, "星河往事"),
    ("【山谷来信】【DVD-RMVB.中字】", FILM, "山谷来信"),
    ("[20251105][月夜の食卓物語] ゲスト特別回 1080p.mkv", TV, "月夜の食卓物語"),
    ("(DivX ITA) Glass Orchard - Ac3 6ch.avi", FILM, "Glass Orchard"),
    ("[SubGrp] Harbor Chronicle - 09 (NET 1920x1080 AVC AAC).mkv", TV, "Harbor Chronicle"),
    # Season, episode, part and count markers in several languages
    ("Harbor Watch S02.1080p.WEB-DL", TV, "Harbor Watch"),
    ("Harbor Watch 2x05 HDTV", TV, "Harbor Watch"),
    ("Harbor Watch Season 2", TV, "Harbor Watch"),
    ("Harbor Watch 2nd Season", TV, "Harbor Watch"),
    ("星河往事第四季06", TV, "星河往事"),
    ("星河往事全26集", TV, "星河往事"),
    ("Зимний мост (Сезон 5)", TV, "Зимний мост"),
    ("Harbor Watch 33-Bolum", TV, "Harbor Watch"),
    ("Harbor Watch Temporada 2", TV, "Harbor Watch"),
    ("겨울 정원 시즌 2", TV, "겨울 정원"),
    ("겨울 정원.E65.261125.720p.mp4", TV, "겨울 정원"),
    ("星河往事 021.mp4", TV, "星河往事"),
    ("Harbor.Watch.N.9.avi", TV, "Harbor Watch"),
    ("[SubGrp] Glass Orchard Part 2 - 07 [1080p].mkv", TV, "Glass Orchard Part 2"),
    ("[SubGrp] Silver Harbor - S02E01v2 (WEB 1080p AV1).mkv", TV, "Silver Harbor"),
    ("Silver.Harbor.S04E03HDTV.Subtitulado.mp4", TV, "Silver Harbor"),
    # Broadcast dates
    ("2026.03.07 Morning Journal 720p.mkv", TV, "Morning Journal"),
    ("Morning.Journal.2026.07.19.Guest.Name.720p.WEB-DL", TV, "Morning Journal"),
    ("Harbor.Ring.RAW.2026.11.16.720p.WEB-DL", TV, "Harbor Ring Raw"),
    ("[SubGrp] Silver Harbor - 05 RAW [1080p].mkv", TV, "Silver Harbor"),
    # Words that look like tags but belong to the title
    ("The Italian Baker (2020) 1080p BluRay", FILM, "The Italian Baker"),
    ("Uncut Diamonds 2019 1080p WEB-DL", FILM, "Uncut Diamonds"),
    ("German Chemist 2015 DVDRip", FILM, "German Chemist"),
    ("Harbor Runner 2049 2017 2160p UHD", FILM, "Harbor Runner 2049"),
    ("1926 (2019) 1080p BluRay", FILM, "1926"),
    ("1937", FILM, "1937"),
    ("Silver.Web.2021.1080p.BluRay.mkv", FILM, "Silver Web"),
    ("Shadow Cat [HDTV 1080p]", TV, "Shadow Cat"),
    ("Evening.Raw.2024.05.01.720p.HDTV.mkv", TV, "Evening Raw"),
    ("Station.SG-1-S04-1080p", TV, "Station SG-1"),
    ("Keys.to.the.Valley.S01E02.720p.WEB-DL", TV, "Keys to the Valley"),
    ("You Can (Not) Stop (2020) [1080p]", FILM, "You Can (Not) Stop"),
    # Two languages: one title, never both joined
    ("Зимний мост / Winter Bridge (2024)", FILM, "Зимний мост"),
    ("Зимний мост(Winter Bridge)1994.BDRip.mkv", FILM, "Зимний мост"),
    ("Silver Bridge (Серебряный мост) 2022.avi", FILM, "Silver Bridge"),
]
FROM_FILES = [
    ("deadbeef0123456789abcdef", [{"path": "d/sample.mkv", "size": 10}, {"path": "d/Silver.Harbor.2021.1080p.mkv", "size": 900}], FILM, "Silver Harbor"),
    ("www.example.com", ["readme.txt", "Glass_Orchard_2022_720p.mp4"], FILM, "Glass Orchard"),
    ("S01E02", [{"path": "Morning.Journal.S01E02.720p.mkv", "size": 500}], TV, "Morning Journal"),
    ("RUS", [{"path": "Winter_Bridge.ac3", "size": 200}], FILM, "Winter Bridge"),
]
YEARS = [
    ("Silver.Harbor.2021.1080p.BluRay", "Silver Harbor", 2021),
    ("1926 (2019) 1080p", "1926", 2019),
    ("Harbor Runner 2049 2017 2160p", "Harbor Runner 2049", 2017),
    ("(1978) Glass Orchard", "Glass Orchard", 1978),
    ("Silver Harbor 1920x1080 WEB-DL", "Silver Harbor", None),
    ("Silver Harbor 2160p", "Silver Harbor", None),
    ("1937", "1937", None),
    ("Silver_Harbor,2014", "Silver Harbor", 2014),
]
HOSTILE = ["", None, 12345, "!!!---...", "\ud800\udfff", "[" * 4000, "a." * 5000, "(2020" * 2000, "第1季" * 3000, " - 01" * 3000,
           "Title (HD" + ".+" * 45 + "!) 2024", "Title (WEB" + "+" * 90 + ")", "Title 2024 " + "." * 500, "Title" + ". " * 300 + "x"]


class TitleReaderTests(unittest.TestCase):
    def test_titles(self) -> None:
        for name, is_tv, expected in TITLES:
            with self.subTest(name):
                self.assertEqual(read_title(name, is_tv=is_tv), expected)

    def test_title_from_the_main_media_file(self) -> None:
        for name, files, is_tv, expected in FROM_FILES:
            with self.subTest(name):
                self.assertEqual(read_title(name, files, is_tv=is_tv), expected)

    def test_years(self) -> None:
        for name, title, expected in YEARS:
            with self.subTest(name):
                self.assertEqual(read_year(name, title), expected)

    def test_hostile_names_are_cheap_and_never_raise(self) -> None:
        start = time.perf_counter()
        for name in HOSTILE:
            self.assertIsInstance(read_title(name, None, is_tv=True), str)
            read_year(name, "x")
        self.assertLess(time.perf_counter() - start, 0.5)


if __name__ == "__main__":
    unittest.main()
