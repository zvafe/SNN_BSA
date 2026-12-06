import pytest
from factory_mes_sim.inventory import StorageInventory
from factory_mes_sim.intake_buffer import PrimaryLineBuffer
from factory_mes_sim.cargo_manifest import CargoManifest

def test_inventory_atomic_reservation():
    inv = StorageInventory(initial_stock=10)
    bay = 'bay_virginia_a1'
    assert inv.get_unreserved_stock(bay) == 10

    # Reserve 6 units
    ok = inv.reserve('order_1', bay, 6)
    assert ok is True
    assert inv.get_unreserved_stock(bay) == 4

    # Try to reserve 5 units (only 4 available) -> should fail
    ok_fail = inv.reserve('order_2', bay, 5)
    assert ok_fail is False
    assert inv.get_unreserved_stock(bay) == 4

    # Commit pickup for order_1
    res = inv.commit_pickup('order_1')
    assert res == (bay, 'virginia', 6)
    assert inv.bays[bay]['available'] == 4
    assert inv.bays[bay]['reserved'] == 0
    assert inv.get_unreserved_stock(bay) == 4

    # Test rollback
    inv.reserve('order_3', bay, 3)
    assert inv.get_unreserved_stock(bay) == 1
    inv.rollback('order_3')
    assert inv.get_unreserved_stock(bay) == 4

def test_intake_buffer_depletion_and_starvation():
    buffer = PrimaryLineBuffer(
        line_id='primary_line_1',
        recipe_ingredients=['virginia', 'burley'],
        capacity_per_ingredient=10.0,
        initial_fill_ratio=0.1,  # 1.0 unit each
        drain_rate_per_sec=0.5
    )

    assert buffer.buffers['virginia'] == 1.0
    assert buffer.total_starvation_time == 0.0

    # Step 1.0 second: drains 0.5 units -> 0.5 left
    buffer.step(1.0)
    assert pytest.approx(buffer.buffers['virginia'], 0.01) == 0.5
    assert buffer.total_starvation_time == 0.0

    # Step 2.0 seconds: drains 1.0 units -> buffer reaches 0.0 at 1.0s and starves for 1.0s
    buffer.step(2.0)
    assert buffer.buffers['virginia'] == 0.0
    assert buffer.total_starvation_time > 0.0

    # Receive delivery of 5.0 units
    buffer.receive_delivery('virginia', 5.0)
    assert buffer.buffers['virginia'] == 5.0
    assert buffer.get_urgency('virginia') < 1.0

def test_cargo_manifest_capacity():
    # Scout AMR (capacity 1)
    scout = CargoManifest(max_capacity=1)
    assert scout.can_load(1) is True
    assert scout.can_load(2) is False
    scout.load('virginia', 1)
    assert scout.is_full is True
    assert scout.can_load(1) is False

    # Heavy carrier (capacity 3)
    carrier = CargoManifest(max_capacity=3)
    carrier.load('virginia', 2)
    assert carrier.current_load == 2
    assert carrier.can_load(1) is True
    assert carrier.can_load(2) is False
    carrier.load('burley', 1)
    assert carrier.is_full is True
