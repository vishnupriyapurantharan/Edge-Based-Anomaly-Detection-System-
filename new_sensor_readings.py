# -*- coding: utf-8 -*-
import smbus
import time
import board
import adafruit_dht

# Constants for PCF8591
I2C_ADDRESS = 0x48  # Default I2C address of PCF8591
CONTROL_BYTE = 0x40  # Enable analog input (AIN0 by default) 

# Initialize I2C
bus = smbus.SMBus(1)  # Use I2C bus 1 (Raspberry Pi)

# Initialize the DHT11 sensor on GPIO 26
dht_device = adafruit_dht.DHT11(board.D26)

def read_analog(channel):
    """Read from an analog channel (AIN0-AIN3) of PCF8591"""
    if channel < 0 or channel > 3:
        raise ValueError("Channel must be between 0 and 3")
    control = CONTROL_BYTE + channel
    bus.write_byte(I2C_ADDRESS, control)
    bus.read_byte(I2C_ADDRESS)      # Dummy read (first is unreliable)
    value = bus.read_byte(I2C_ADDRESS)
    return value

if __name__ == "__main__":
    try:
        print("="*50)
        print("SENSOR READING - Raspberry Pi 3 B+")
        print("PCF8591 Sensor Configuration:")
        print("  AIN0: LDR (Light Sensor - Built-in)")
        print("  AIN1: FSR (Force Sensor)")
        print("  AIN2: MQ2 (Gas Sensor)")
        print("  GPIO26: DHT11 (Temperature & Humidity)")
        print("="*50)
        print()
        
        while True:
            # AIN0: LDR (Built-in Light Sensor on PCF8591)
            ldr_value = read_analog(0)
            print(f"LDR Sensor (AIN0): Analog Value = {ldr_value}")

            # AIN1: FSR Force Sensor
            force_value = read_analog(1)
            print(f"Force Sensor (AIN1): Analog Value = {force_value}")

            # AIN2: MQ2 Gas Sensor
            mq2_value = read_analog(2)
            print(f"MQ2 Gas Sensor (AIN2): Analog Value = {mq2_value}")

            # GPIO26: DHT11 Temperature and Humidity Sensor
            try:
                temp = dht_device.temperature
                humidity = dht_device.humidity
                print(f"DHT11 Sensor: Temperature = {temp:.2f} deg C, Humidity = {humidity:.2f}%")

            except RuntimeError as e:
                print(f"DHT11 Error: {e}")
            except Exception as e:
                print(f"DHT11 Unexpected Error: {e}")

            print("-"*50)
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        try:
            bus.close()
            dht_device.exit()
            print("Sensors closed successfully.")
        except:
            pass
