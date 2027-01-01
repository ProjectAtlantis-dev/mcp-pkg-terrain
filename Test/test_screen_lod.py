"""Offline screen-error and quadtree regression tests."""

import sqlite3
import unittest

import numpy as np

from dynamic_functions.Terrain.camera_lod import _coarse_lod_neighbors
from dynamic_functions.Terrain.Database import schema
from dynamic_functions.Terrain.Database.tiles import GRID_N, write_dem
from dynamic_functions.Terrain.screen_lod import parse_screen_lod, select_screen_tiles
from dynamic_functions.Terrain.terrain_config import GREENLAND_BBOX, MAX_TILE_DEPTH
from dynamic_functions.Terrain.tile_address import ancestor_tile_ids, tile_bounds


class ScreenLodTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        schema.create(self.db)
        self.west = "11-693-394"
        self.east = "11-694-394"
        _, south, self.x, north = tile_bounds(self.west, GREENLAND_BBOX)
        self.y = (south + north) / 2
        for tile_id, z in ((self.west, 0), (self.east, 1200)):
            write_dem(self.db, tile_id, np.full((GRID_N, GRID_N), z, np.float32),
                      "arcticdem_10m", "EGM2008")

    def select(self, height, focal=1000, previous=()):
        return select_screen_tiles(
            self.db, self.x, self.y, 20000, MAX_TILE_DEPTH,
            height=height, focal=focal, previous=set(previous),
        )

    def test_projected_error_tracks_relief_zoom_and_previous_splits(self):
        view = self.select(2300)
        self.assertIn(self.east, view["lodSplits"])
        self.assertNotIn(self.west, view["lodSplits"])
        self.assertIn(self.west, self.select(2300, 1300)["lodSplits"])
        self.assertIn(self.west, self.select(2300, previous=[self.west])["lodSplits"])
        self.assertNotIn(self.west, self.select(3000, previous=[self.west])["lodSplits"])

    def test_ring_and_budget(self):
        for focal in (300, 1250, 10000):
            view = self.select(1262, focal)
            ids = set(view["tileIds"])
            self.assertLessEqual(len(ids), 2500)
            self.assertFalse(_coarse_lod_neighbors(list(ids)))
            self.assertTrue(all(ids.isdisjoint(ancestor_tile_ids(t)) for t in ids))
            for angle in np.linspace(0, 2 * np.pi, 360, endpoint=False):
                x = self.x + 850 + 19999 * np.cos(angle)
                y = self.y + 19999 * np.sin(angle)
                self.assertTrue(any(
                    a <= x <= c and b <= y <= d
                    for a, b, c, d in (t["bbox"] for t in view["tiles"])
                ))

    def test_stationary_selection_does_not_depend_on_placeholder_rows(self):
        before = self.select(1262)
        again = self.select(1262, previous=before["lodSplits"])
        self.assertEqual(before["tileIds"], again["tileIds"])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM synthetic_tiles").fetchone()[0], 0)

    def test_invalid_projection(self):
        for params in ({"focalLengthPx": 0}, {"cameraHeightM": float("nan")},
                       {"splits": ["99999-0-0"]}, {"splits": ["2-9-0"]}):
            with self.assertRaises((ValueError, TypeError)):
                parse_screen_lod({"cameraHeightM": 100, "focalLengthPx": 850, **params})

    def test_viewer_demand_uses_one_selection_and_keeps_real_misses(self):
        from unittest.mock import patch
        from dynamic_functions.Terrain import demand
        from dynamic_functions.Terrain.http_adapter import parse_tiles_request

        arguments = parse_tiles_request(
            {"sx": self.x, "sy": self.y, "agl": 10000, "range": 1800},
            {"screenLod": {"cameraHeightM": 1262, "focalLengthPx": 950}},
        )
        arguments.pop("legacy_json")
        with patch.object(demand, "submit_camera_demand_from_selection") as submit, \
             patch.object(demand, "_browser_pipeline_fields", return_value={}), \
             patch.object(demand, "select_lod_tiles", side_effect=AssertionError):
            submit.return_value = {"submitted": {}}
            _, header = demand.compose_camera_demand_binary_from_ready_data(self.db, **arguments)
        submit.assert_called_once()
        selection = submit.call_args.args[1]
        targets = set(selection["tileIds"])
        self.assertEqual(header["lodSplits"], selection["lodSplits"])
        self.assertGreater(header["requestedDepthCap"], 11)
        self.assertEqual(targets, {t["id"] for t in header["tiles"] + header["missing"]})
        candidates = demand.demand_candidates(self.db, list(targets))
        self.assertEqual(set(candidates["dem"]), {t["id"] for t in header["missing"]})
        self.assertTrue(any(t["source"] == "parent_resampled" for t in header["tiles"]))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM tiles WHERE heightmap IS NOT NULL").fetchone()[0], 2)

    def test_composition_cannot_mutate_the_survey_used_for_lod(self):
        from dynamic_functions.Terrain.Database.tiles import read_dem_payload, read_lod_surface

        _, survey = read_lod_surface(self.db, self.east)
        self.assertFalse(survey.flags.writeable)
        payload = read_dem_payload(self.db, self.east)
        payload["heightmap"][:] = 0
        payload["confidence_map"][:] = 0
        fresh = read_dem_payload(self.db, self.east)
        self.assertTrue((fresh["heightmap"] == 1200).all())
        self.assertTrue((fresh["confidence_map"] > 0).all())
        self.db.execute("DELETE FROM tiles WHERE tile_id=?", (self.east,))
        self.assertIsNone(read_lod_surface(self.db, self.east))
