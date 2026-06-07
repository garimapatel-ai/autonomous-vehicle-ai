"""Tests for the synthetic driving data generator."""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.utils.data_generator import DrivingDataGenerator, DrivingFrame


class TestDrivingDataGenerator:

    def setup_method(self):
        self.gen = DrivingDataGenerator(n_frames=100)

    def test_generate_returns_dataframe(self, tmp_path):
        df = self.gen.generate(output_dir=str(tmp_path))
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100

    def test_expected_columns(self, tmp_path):
        df = self.gen.generate(output_dir=str(tmp_path))
        required = ['frame_id', 'ego_velocity_ms', 'action_label', 'weather',
                    'road_type', 'traffic_density', 'n_objects']
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_action_labels_valid(self, tmp_path):
        df = self.gen.generate(output_dir=str(tmp_path))
        valid_actions = set(DrivingDataGenerator.ACTIONS)
        assert set(df['action_label'].unique()).issubset(valid_actions)

    def test_velocity_range(self, tmp_path):
        df = self.gen.generate(output_dir=str(tmp_path))
        assert df['ego_velocity_ms'].min() >= 0
        assert df['ego_velocity_ms'].max() <= 35

    def test_objects_generated(self):
        objs = self.gen._generate_objects('urban', 'heavy')
        assert len(objs) > 0
        for obj in objs:
            assert 'class_name' in obj
            assert 'depth_m' in obj
            assert obj['depth_m'] >= 3

    def test_lane_markings_per_road_type(self):
        highway_lanes = self.gen._generate_lane_markings('highway')
        parking_lanes = self.gen._generate_lane_markings('parking_lot')
        assert len(highway_lanes) > len(parking_lanes)

    def test_output_files_created(self, tmp_path):
        self.gen.generate(output_dir=str(tmp_path))
        assert (tmp_path / 'processed' / 'driving_frames.csv').exists()
        assert (tmp_path / 'raw' / 'sample_frames.json').exists()


class TestObjectGeneration:

    def setup_method(self):
        self.gen = DrivingDataGenerator(n_frames=10)

    def test_empty_density_produces_few_objects(self):
        objs = self.gen._generate_objects('highway', 'empty')
        assert len(objs) <= 2

    def test_congested_density_produces_many_objects(self):
        counts = [len(self.gen._generate_objects('urban', 'congested')) for _ in range(20)]
        assert np.mean(counts) > 10

    def test_confidence_in_range(self):
        objs = self.gen._generate_objects('urban', 'moderate')
        for obj in objs:
            assert 0.6 <= obj['confidence'] <= 0.99
